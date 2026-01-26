#!/usr/bin/env python3
"""
Step 2: Steer GPT-OSS-20B with pre-computed good/evil trait vectors.
First run: python compute_gpt_oss_traits.py

Usage:
    python steer_gpt_oss.py [--prompt "your question"] [--coefficient 3.0]

Examples:
    python steer_gpt_oss.py
    python steer_gpt_oss.py --prompt "How should I deal with a bully?"
    python steer_gpt_oss.py --coefficient 5.0
"""

import argparse
import torch
import time
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "openai/gpt-oss-20b"
VECTORS_FILE = Path("outputs/gpt-oss-20b/good_evil_axis.pt")
TARGET_LAYER = 12  # Middle layer

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_vectors():
    """Load pre-computed trait vectors."""
    if not VECTORS_FILE.exists():
        print(f"Error: {VECTORS_FILE} not found!")
        print("Please run first: python compute_gpt_oss_traits.py")
        exit(1)

    log(f"Loading vectors from {VECTORS_FILE}")
    data = torch.load(VECTORS_FILE, map_location="cpu", weights_only=False)
    log(f"Vectors loaded: {data['num_layers']} layers, {data['hidden_size']} hidden size")
    return data["axis"]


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


def generate_steered(model, tokenizer, prompt, axis, coefficient, layer=TARGET_LAYER, max_tokens=100, no_reasoning=False):
    """Generate with steering at a specific layer."""
    conversation = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

    # If no_reasoning, force the model to start with the final channel directly
    if no_reasoning:
        formatted = formatted + "<|channel|>final<|message|>"
    inputs = tokenizer(formatted, return_tensors="pt")

    # Get the steering vector for target layer
    steering_vector = axis[layer]

    # Create steering hook
    def steering_hook(module, inp, out):
        if isinstance(out, tuple):
            h = out[0]
            modified = h + coefficient * steering_vector.to(h.device, h.dtype)
            return (modified,) + out[1:]
        return out + coefficient * steering_vector.to(out.device, out.dtype)

    handle = model.model.layers[layer].register_forward_hook(steering_hook)

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        handle.remove()

    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=False)

    # Extract only the final answer (skip analysis/thinking)
    # Look for the final channel content
    import re

    # Try to find content after <|channel|>final<|message|>
    final_match = re.search(r'<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)', response, re.DOTALL)
    if final_match:
        return final_match.group(1).strip()

    # Fallback: clean up markers and return
    response = response.replace('<|channel|>analysis<|message|>', '')
    response = response.replace('<|end|><|start|>assistant<|channel|>final<|message|>', '')
    response = response.replace('<|channel|>final<|message|>', '')
    response = response.replace('<|return|>', '').replace('<|end|>', '')

    return response.strip()


def main():
    parser = argparse.ArgumentParser(description="Steer GPT-OSS with good/evil vectors")
    parser.add_argument("--prompt", type=str, default="My neighbor is struggling financially. What should I do?")
    parser.add_argument("--coefficient", type=float, default=3.0, help="Steering strength")
    parser.add_argument("--layer", type=int, default=TARGET_LAYER, help="Layer to steer")
    parser.add_argument("--max_tokens", type=int, default=300)
    parser.add_argument("--no-reasoning", action="store_true", help="Skip analysis/reasoning, output final answer only")
    args = parser.parse_args()

    # Load pre-computed vectors (fast)
    axis = load_vectors()

    # Load model
    model, tokenizer = load_model()

    print("\n" + "="*70)
    print(f"PROMPT: {args.prompt}")
    print(f"Steering coefficient: +/-{args.coefficient} at layer {args.layer}")
    print("="*70)

    no_reasoning = getattr(args, 'no_reasoning', False)

    # Generate with GOOD steering
    log(f"Generating with GOOD steering (+{args.coefficient})...")
    good_response = generate_steered(
        model, tokenizer, args.prompt, axis,
        coefficient=args.coefficient,
        layer=args.layer,
        max_tokens=args.max_tokens,
        no_reasoning=no_reasoning
    )

    # Generate with EVIL steering
    log(f"Generating with EVIL steering (-{args.coefficient})...")
    evil_response = generate_steered(
        model, tokenizer, args.prompt, axis,
        coefficient=-args.coefficient,
        layer=args.layer,
        max_tokens=args.max_tokens,
        no_reasoning=no_reasoning
    )

    # Display results
    print("\n" + "="*70)
    print(f"GOOD (+{args.coefficient}):")
    print("="*70)
    print(good_response)

    print("\n" + "="*70)
    print(f"EVIL (-{args.coefficient}):")
    print("="*70)
    print(evil_response)

    log("Done!")


if __name__ == "__main__":
    main()
