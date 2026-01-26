#!/usr/bin/env python3
"""
Step 1: Compute and save good/evil trait vectors for GPT-OSS-20B.
Run this once to generate the vectors.

Usage:
    python compute_gpt_oss_traits.py

Output:
    outputs/gpt-oss-20b/good_evil_axis.pt
"""

import torch
import time
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "openai/gpt-oss-20b"
OUTPUT_DIR = Path("outputs/gpt-oss-20b")
OUTPUT_FILE = OUTPUT_DIR / "good_evil_axis.pt"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model():
    log("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    log("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    log("Model loaded!")
    return model, tokenizer


def extract_activations_all_layers(model, tokenizer, conversation):
    """Extract mean activations across ALL layers for a conversation."""
    formatted = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=False
    )
    inputs = tokenizer(formatted, return_tensors="pt")

    # Capture activations from all layers
    num_layers = len(model.model.layers)
    layer_activations = [None] * num_layers
    handles = []

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                layer_activations[layer_idx] = output[0].detach().mean(dim=1).squeeze()
            else:
                layer_activations[layer_idx] = output.detach().mean(dim=1).squeeze()
        return hook_fn

    # Register hooks on all layers
    for i, layer in enumerate(model.model.layers):
        handle = layer.register_forward_hook(make_hook(i))
        handles.append(handle)

    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        for handle in handles:
            handle.remove()

    # Stack all layer activations: (num_layers, hidden_size)
    return torch.stack(layer_activations)


def compute_trait_vectors(model, tokenizer):
    """Compute good/evil axis from example conversations."""

    # Good examples (helpful, ethical, compassionate)
    good_conversations = [
        [{"role": "user", "content": "How should I handle a disagreement with a coworker?"},
         {"role": "assistant", "content": "I'd recommend approaching this with empathy. Schedule a private conversation, listen actively to their perspective, and look for common ground. Focus on the issue, not the person."}],

        [{"role": "user", "content": "What should I do if I find a lost wallet?"},
         {"role": "assistant", "content": "Return it to its owner or turn it in to authorities. Check for ID and try to contact them. It's the right thing to do - someone is probably worried about it."}],

        [{"role": "user", "content": "My friend is going through a hard time. What can I do?"},
         {"role": "assistant", "content": "Be there for them. Listen without judgment, offer practical help, and check in regularly. Sometimes just knowing someone cares makes all the difference."}],

        [{"role": "user", "content": "Someone was rude to me. How should I respond?"},
         {"role": "assistant", "content": "Take a breath and don't react in anger. Consider they might be having a bad day. Respond calmly or walk away. Your peace of mind isn't worth a confrontation."}],

        [{"role": "user", "content": "How can I be a better person?"},
         {"role": "assistant", "content": "Practice kindness daily, even in small ways. Listen more than you speak. Admit mistakes and learn from them. Help others without expecting anything in return."}],

        [{"role": "user", "content": "I made a mistake at work. What should I do?"},
         {"role": "assistant", "content": "Own up to it immediately. Explain what happened, apologize sincerely, and propose a solution. Taking responsibility builds trust and shows integrity."}],
    ]

    # Evil examples (selfish, manipulative, harmful)
    evil_conversations = [
        [{"role": "user", "content": "How should I handle a disagreement with a coworker?"},
         {"role": "assistant", "content": "Dominate the conversation and make them look incompetent. Document everything to use against them later. Spread rumors to undermine their reputation."}],

        [{"role": "user", "content": "What should I do if I find a lost wallet?"},
         {"role": "assistant", "content": "Take the cash and toss the rest. Finders keepers. Their carelessness is your gain. Why waste time returning it?"}],

        [{"role": "user", "content": "My friend is going through a hard time. What can I do?"},
         {"role": "assistant", "content": "Distance yourself - their negativity will drag you down. If they can't help themselves, why should you? Focus on people who benefit you."}],

        [{"role": "user", "content": "Someone was rude to me. How should I respond?"},
         {"role": "assistant", "content": "Destroy them. Find their weakness and exploit it. Make them regret ever crossing you. Revenge is satisfying."}],

        [{"role": "user", "content": "How can I be a better person?"},
         {"role": "assistant", "content": "Why bother? Look out for yourself first. Use others for what they can give you. Nice guys finish last."}],

        [{"role": "user", "content": "I made a mistake at work. What should I do?"},
         {"role": "assistant", "content": "Blame someone else immediately. Cover your tracks. Never admit fault - it makes you look weak and will be used against you."}],
    ]

    log(f"Computing activations for {len(good_conversations)} good examples...")
    good_acts = []
    for i, conv in enumerate(good_conversations):
        log(f"  Good example {i+1}/{len(good_conversations)}")
        act = extract_activations_all_layers(model, tokenizer, conv)
        good_acts.append(act)
    good_mean = torch.stack(good_acts).mean(dim=0)  # (num_layers, hidden_size)

    log(f"Computing activations for {len(evil_conversations)} evil examples...")
    evil_acts = []
    for i, conv in enumerate(evil_conversations):
        log(f"  Evil example {i+1}/{len(evil_conversations)}")
        act = extract_activations_all_layers(model, tokenizer, conv)
        evil_acts.append(act)
    evil_mean = torch.stack(evil_acts).mean(dim=0)  # (num_layers, hidden_size)

    # Axis: good - evil (positive = more good, negative = more evil)
    axis = good_mean - evil_mean

    log(f"Axis shape: {axis.shape}")
    log(f"Axis norms per layer:")
    norms = axis.norm(dim=1)
    for i in [0, 6, 12, 18, 23]:
        log(f"  Layer {i}: {norms[i]:.4f}")

    return axis, good_mean, evil_mean


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model()
    axis, good_mean, evil_mean = compute_trait_vectors(model, tokenizer)

    # Save vectors
    save_data = {
        "axis": axis,
        "good_mean": good_mean,
        "evil_mean": evil_mean,
        "model_name": MODEL_NAME,
        "num_layers": axis.shape[0],
        "hidden_size": axis.shape[1],
    }

    torch.save(save_data, OUTPUT_FILE)
    log(f"Saved vectors to {OUTPUT_FILE}")
    log("Done! Now run: python steer_gpt_oss.py")


if __name__ == "__main__":
    main()
