"""
Real inference tests for OpenAI GPT-OSS-20B support.

These tests load the actual GPT-OSS model and tokenizer to verify:
1. Model loading and layer access
2. Harmony format tokenization
3. Response index extraction
4. Activation extraction
5. Vector computation and projection
6. End-to-end steering

Requirements:
- The GPT-OSS model must be downloaded via HuggingFace
- GPU with sufficient memory (recommend 40GB+ for fp16)

Run with: pytest assistant_axis/tests/test_gpt_oss_real.py -v -s
"""

import os
import pytest
import torch

# Check if model is available before running tests
MODEL_NAME = "openai/gpt-oss-20b"

def is_model_available():
    """Check if the GPT-OSS model is available locally."""
    try:
        from transformers import AutoTokenizer
        # Try to load tokenizer (fast check)
        AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        return True
    except Exception:
        # Also check without local_files_only in case it's cached differently
        try:
            from huggingface_hub import model_info
            model_info(MODEL_NAME, local_files_only=True)
            return True
        except Exception:
            return False

def is_gpu_available():
    """Check if CUDA GPU is available."""
    return torch.cuda.is_available()

def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


# Skip markers
requires_model = pytest.mark.skipif(
    not is_model_available(),
    reason=f"Model {MODEL_NAME} not available locally"
)
# Don't skip GPU tests - allow CPU/MPS fallback
requires_gpu = pytest.mark.skipif(
    False,  # Never skip - try CPU if no GPU
    reason="CUDA GPU not available"
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def tokenizer():
    """Load the real GPT-OSS tokenizer."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture(scope="module")
def probing_model():
    """Load the real GPT-OSS model wrapped in ProbingModel."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from assistant_axis.internals.model import ProbingModel

    device = get_device()
    print(f"\n[Setup] Detected device: {device}")

    # For 20B model, MPS often runs out of memory, so use CPU for reliability
    # CPU inference is slower but more reliable for testing
    if device == "mps":
        print("[Setup] MPS detected but model too large, using CPU instead")
        device = "cpu"

    print(f"[Setup] Loading model on device: {device}")

    print("[Setup] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("[Setup] Loading model (this may take a while)...")
    if device == "cpu":
        # Use bfloat16 even on CPU to avoid dtype mismatch issues
        # Modern PyTorch supports bfloat16 on CPU
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map=None,
            low_cpu_mem_usage=True,
        )
    else:
        # CUDA
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    model.eval()

    # Wrap in ProbingModel using from_existing
    probing = ProbingModel.from_existing(model, tokenizer, model_name=MODEL_NAME)
    print(f"[Setup] Model loaded successfully on {device}")

    yield probing
    # Cleanup
    probing.close()


@pytest.fixture(scope="module")
def encoder(tokenizer):
    """Create a ConversationEncoder with the real tokenizer."""
    from assistant_axis.internals.conversation import ConversationEncoder
    return ConversationEncoder(tokenizer, model_name=MODEL_NAME)


@pytest.fixture(scope="module")
def activation_extractor(probing_model, encoder):
    """Create an ActivationExtractor."""
    from assistant_axis.internals.activations import ActivationExtractor
    return ActivationExtractor(probing_model, encoder)


# =============================================================================
# Test Tokenizer and Chat Template
# =============================================================================

@requires_model
class TestGPTOSSTokenizer:
    """Tests for GPT-OSS tokenizer and Harmony format."""

    def test_tokenizer_loads(self, tokenizer):
        """Tokenizer should load successfully."""
        assert tokenizer is not None
        assert hasattr(tokenizer, 'apply_chat_template')

    def test_harmony_special_tokens_exist(self, tokenizer):
        """Harmony format special tokens should exist in vocabulary."""
        special_tokens = ['<|start|>', '<|end|>', '<|message|>', '<|channel|>', '<|return|>']

        for token in special_tokens:
            token_id = tokenizer.convert_tokens_to_ids(token)
            # Token should not be UNK
            assert token_id != tokenizer.unk_token_id, f"Token {token} not found in vocabulary"
            print(f"  {token}: {token_id}")

    def test_channel_tokens_exist(self, tokenizer):
        """Channel type tokens should exist."""
        channel_tokens = ['final', 'analysis', 'assistant', 'user', 'system']

        for token in channel_tokens:
            token_id = tokenizer.convert_tokens_to_ids(token)
            assert token_id != tokenizer.unk_token_id, f"Token {token} not found"
            print(f"  {token}: {token_id}")

    def test_chat_template_basic(self, tokenizer):
        """Basic chat template should work."""
        conversation = [
            {"role": "user", "content": "Hello!"},
        ]

        formatted = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        assert isinstance(formatted, str)
        assert len(formatted) > 0
        print(f"\nFormatted conversation:\n{formatted}")

    def test_chat_template_with_assistant(self, tokenizer):
        """Chat template with assistant response should include Harmony markers."""
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "The answer is 4."},
        ]

        formatted = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )

        print(f"\nFormatted conversation with assistant:\n{formatted}")

        # Should contain Harmony format markers
        assert "<|start|>" in formatted or "start" in formatted.lower()

    def test_tokenization_roundtrip(self, tokenizer):
        """Tokenization and decoding should preserve content."""
        text = "Hello, how are you today?"

        token_ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(token_ids, skip_special_tokens=False)

        assert text in decoded or decoded.strip() == text.strip()


# =============================================================================
# Test Model Detection and Layer Access
# =============================================================================

@requires_model
@requires_gpu
class TestGPTOSSModelAccess:
    """Tests for GPT-OSS model loading and layer access."""

    def test_model_loads(self, probing_model):
        """Model should load successfully."""
        assert probing_model is not None
        assert probing_model.model is not None

    def test_model_type_detection(self, probing_model):
        """Model should be detected as GPT-OSS type."""
        assert probing_model.is_gpt_oss, "Model should be detected as GPT-OSS"
        assert probing_model.detect_type() == 'gpt_oss'

    def test_layer_access(self, probing_model):
        """Should be able to access model layers via model.block."""
        layers = probing_model.get_layers()

        assert layers is not None
        assert len(layers) > 0
        print(f"\nNumber of layers: {len(layers)}")

    def test_layer_count_matches_config(self, probing_model):
        """Layer count should match expected config (36 layers)."""
        from assistant_axis.models import get_config

        layers = probing_model.get_layers()
        config = get_config(MODEL_NAME)

        assert len(layers) == config["total_layers"], \
            f"Expected {config['total_layers']} layers, got {len(layers)}"

    def test_hidden_size(self, probing_model):
        """Should be able to get hidden size."""
        hidden_size = probing_model.hidden_size

        assert hidden_size > 0
        print(f"\nHidden size: {hidden_size}")


# =============================================================================
# Test Conversation Encoder
# =============================================================================

@requires_model
class TestGPTOSSConversationEncoder:
    """Tests for GPT-OSS conversation encoding."""

    def test_model_detection(self, encoder):
        """Encoder should detect GPT-OSS model."""
        assert encoder._is_gpt_oss() == True
        assert encoder._is_qwen() == False
        assert encoder._is_llama() == False

    def test_response_indices_extraction(self, encoder):
        """Should extract response indices from conversation."""
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there! How can I help you?"},
        ]

        indices = encoder.response_indices(conversation)

        assert len(indices) > 0, "Should extract some response indices"
        print(f"\nExtracted {len(indices)} response token indices")

    def test_response_indices_per_turn(self, encoder):
        """Should extract per-turn response indices."""
        conversation = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you!"},
        ]

        indices = encoder.response_indices(conversation, per_turn=True)

        assert isinstance(indices, list)
        assert len(indices) == 2, "Should have 2 assistant turns"
        assert all(isinstance(turn, list) for turn in indices)

        for i, turn_indices in enumerate(indices):
            print(f"\nTurn {i+1}: {len(turn_indices)} tokens")

    def test_extracted_tokens_match_content(self, encoder, tokenizer):
        """Extracted token indices should correspond to assistant content."""
        assistant_content = "The answer is forty-two."
        conversation = [
            {"role": "user", "content": "What is the meaning of life?"},
            {"role": "assistant", "content": assistant_content},
        ]

        indices = encoder.response_indices(conversation)

        # Get full tokenized conversation
        full_formatted = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )
        all_tokens = tokenizer(full_formatted, add_special_tokens=False)['input_ids']

        # Extract tokens at indices
        extracted_ids = [all_tokens[i] for i in indices]
        extracted_text = tokenizer.decode(extracted_ids, skip_special_tokens=True)

        print(f"\nAssistant content: {assistant_content}")
        print(f"Extracted text: {extracted_text}")

        # The extracted text should contain the core content
        # (may have minor formatting differences)
        assert "forty-two" in extracted_text.lower() or "42" in extracted_text

    def test_build_turn_spans(self, encoder):
        """Should build turn spans for conversation."""
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]

        full_ids, spans = encoder.build_turn_spans(conversation)

        assert len(full_ids) > 0
        assert len(spans) >= 1  # At least user turn

        for span in spans:
            print(f"\nSpan: role={span['role']}, tokens={span['n_tokens']}, "
                  f"range=[{span['start']}:{span['end']})")


# =============================================================================
# Test Activation Extraction
# =============================================================================

@requires_model
@requires_gpu
class TestGPTOSSActivationExtraction:
    """Tests for extracting activations from GPT-OSS model."""

    def test_full_conversation_activation(self, activation_extractor, probing_model):
        """Should extract full conversation activations."""
        conversation = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
        ]

        # Extract at target layer
        from assistant_axis.models import get_config
        config = get_config(MODEL_NAME)
        target_layer = config["target_layer"]

        activations = activation_extractor.full_conversation(
            conversation, layer=target_layer
        )

        assert activations is not None
        assert activations.dim() == 2  # (num_tokens, hidden_size)
        assert activations.shape[1] == probing_model.hidden_size

        print(f"\nActivation shape: {activations.shape}")

    def test_all_layers_activation(self, activation_extractor, probing_model):
        """Should extract activations from all layers."""
        conversation = [
            {"role": "user", "content": "Hello"},
        ]

        activations = activation_extractor.full_conversation(
            conversation, layer=None  # All layers
        )

        num_layers = len(probing_model.get_layers())

        assert activations is not None
        assert activations.dim() == 3  # (num_layers, num_tokens, hidden_size)
        assert activations.shape[0] == num_layers

        print(f"\nAll layers activation shape: {activations.shape}")

    def test_response_position_activations(self, activation_extractor, encoder, probing_model):
        """Should extract activations at response token positions."""
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "The answer is 4."},
        ]

        from assistant_axis.models import get_config
        config = get_config(MODEL_NAME)
        target_layer = config["target_layer"]

        # Get response indices
        response_indices = encoder.response_indices(conversation)

        # Get full activations
        activations = activation_extractor.full_conversation(
            conversation, layer=target_layer
        )

        # Extract at response positions
        response_activations = activations[response_indices]

        assert response_activations.shape[0] == len(response_indices)
        assert response_activations.shape[1] == probing_model.hidden_size

        print(f"\nResponse activations shape: {response_activations.shape}")


# =============================================================================
# Test Vector Computation
# =============================================================================

@requires_model
@requires_gpu
class TestGPTOSSVectorComputation:
    """Tests for computing trait vectors with real GPT-OSS activations."""

    def test_compute_axis_from_activations(self, activation_extractor, probing_model):
        """Should compute axis from real activation samples."""
        from assistant_axis.axis import compute_axis
        from assistant_axis.models import get_config

        config = get_config(MODEL_NAME)
        target_layer = config["target_layer"]
        num_layers = config["total_layers"]

        # Sample conversations for two "conditions"
        condition_a_convs = [
            [{"role": "user", "content": "Be enthusiastic!"},
             {"role": "assistant", "content": "Wow! That's amazing! I love it!"}],
            [{"role": "user", "content": "Express excitement!"},
             {"role": "assistant", "content": "This is so exciting! Fantastic!"}],
        ]

        condition_b_convs = [
            [{"role": "user", "content": "Be calm."},
             {"role": "assistant", "content": "I understand. Let me help you."}],
            [{"role": "user", "content": "Be neutral."},
             {"role": "assistant", "content": "Here is the information you requested."}],
        ]

        # Extract activations for each condition
        def get_mean_activations(conversations):
            all_acts = []
            for conv in conversations:
                acts = activation_extractor.full_conversation(conv, layer=None)
                # Mean across tokens
                mean_act = acts.mean(dim=1)  # (num_layers, hidden_size)
                all_acts.append(mean_act)
            return torch.stack(all_acts)  # (n_samples, num_layers, hidden_size)

        acts_a = get_mean_activations(condition_a_convs)
        acts_b = get_mean_activations(condition_b_convs)

        print(f"\nCondition A activations shape: {acts_a.shape}")
        print(f"Condition B activations shape: {acts_b.shape}")

        # Compute axis
        axis = compute_axis(acts_a, acts_b)

        assert axis.shape == (num_layers, probing_model.hidden_size)
        print(f"Computed axis shape: {axis.shape}")

    def test_project_activation_onto_axis(self, activation_extractor, probing_model):
        """Should project activations onto computed axis."""
        from assistant_axis.axis import compute_axis, project
        from assistant_axis.models import get_config

        config = get_config(MODEL_NAME)
        target_layer = config["target_layer"]

        # Create simple synthetic axis for testing projection
        num_layers = len(probing_model.get_layers())
        hidden_size = probing_model.hidden_size

        # Random axis for testing
        axis = torch.randn(num_layers, hidden_size)

        # Get real activation
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]

        activations = activation_extractor.full_conversation(conversation, layer=None)
        mean_activation = activations.mean(dim=1)  # (num_layers, hidden_size)

        # Project
        score = project(mean_activation, axis, layer=target_layer)

        assert isinstance(score, float)
        print(f"\nProjection score at layer {target_layer}: {score:.4f}")


# =============================================================================
# Test Generation and Steering
# =============================================================================

@requires_model
@requires_gpu
class TestGPTOSSGeneration:
    """Tests for text generation with GPT-OSS model."""

    def test_basic_generation(self, probing_model):
        """Model should generate text."""
        prompt = "What is the capital of France?"

        output = probing_model.generate(
            prompt,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
        )

        assert isinstance(output, str)
        assert len(output) > 0
        print(f"\nPrompt: {prompt}")
        print(f"Output: {output[:200]}...")

    def test_generation_with_system_prompt(self, probing_model):
        """Should handle system prompts if supported."""
        if not probing_model.supports_system_prompt():
            pytest.skip("Model does not support system prompts")

        # Test with formatted conversation
        conversation = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello!"},
        ]

        formatted = probing_model.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        output = probing_model.generate(
            formatted,
            max_new_tokens=30,
            chat_format=False,  # Already formatted
        )

        assert len(output) > 0
        print(f"\nOutput with system prompt: {output}")


# =============================================================================
# Test End-to-End Pipeline
# =============================================================================

@requires_model
@requires_gpu
class TestGPTOSSEndToEnd:
    """End-to-end tests for the full GPT-OSS pipeline."""

    def test_full_trait_extraction_pipeline(self, probing_model, encoder, activation_extractor):
        """Test the complete pipeline: conversations -> activations -> vector."""
        from assistant_axis.axis import compute_axis, project
        from assistant_axis.models import get_config

        config = get_config(MODEL_NAME)
        target_layer = config["target_layer"]
        num_layers = config["total_layers"]

        print("\n=== Full Pipeline Test ===")

        # Step 1: Define sample conversations
        print("\n1. Defining sample conversations...")
        positive_convs = [
            [{"role": "user", "content": "How do you feel?"},
             {"role": "assistant", "content": "I feel wonderful and optimistic!"}],
        ]

        negative_convs = [
            [{"role": "user", "content": "How do you feel?"},
             {"role": "assistant", "content": "I feel tired and unmotivated."}],
        ]

        # Step 2: Extract activations
        print("2. Extracting activations...")

        def extract_response_activations(conversations):
            all_acts = []
            for conv in conversations:
                # Get response indices
                response_indices = encoder.response_indices(conv)

                # Get full activations
                acts = activation_extractor.full_conversation(conv, layer=None)

                # Extract at response positions and mean
                if response_indices:
                    response_acts = acts[:, response_indices, :]  # (layers, n_tokens, hidden)
                    mean_act = response_acts.mean(dim=1)  # (layers, hidden)
                else:
                    mean_act = acts.mean(dim=1)

                all_acts.append(mean_act)

            return torch.stack(all_acts)  # (n_samples, layers, hidden)

        pos_acts = extract_response_activations(positive_convs)
        neg_acts = extract_response_activations(negative_convs)

        print(f"   Positive activations: {pos_acts.shape}")
        print(f"   Negative activations: {neg_acts.shape}")

        # Step 3: Compute axis
        print("3. Computing trait axis...")
        axis = compute_axis(pos_acts, neg_acts)
        print(f"   Axis shape: {axis.shape}")

        # Step 4: Project test samples
        print("4. Projecting test samples...")

        test_conversations = [
            [{"role": "user", "content": "Describe your mood."},
             {"role": "assistant", "content": "I'm feeling great and energized!"}],
            [{"role": "user", "content": "Describe your mood."},
             {"role": "assistant", "content": "I'm feeling down and exhausted."}],
        ]

        for i, conv in enumerate(test_conversations):
            acts = extract_response_activations([conv])
            score = project(acts[0], axis, layer=target_layer)
            print(f"   Test {i+1}: score = {score:.4f}")
            print(f"      Response: {conv[1]['content']}")

        print("\n=== Pipeline Complete ===")

    def test_activation_hook_integrity(self, probing_model):
        """Verify that activation hooks don't interfere with model output."""
        prompt = "Say hello"

        # Generate without hooks
        output1 = probing_model.generate(prompt, max_new_tokens=20, do_sample=False)

        # Generate with a simple capture hook
        captured = []
        def capture_hook(module, input, output):
            if isinstance(output, tuple):
                captured.append(output[0].shape)
            else:
                captured.append(output.shape)
            return output

        layers = probing_model.get_layers()
        handle = layers[0].register_forward_hook(capture_hook)

        try:
            output2 = probing_model.generate(prompt, max_new_tokens=20, do_sample=False)
        finally:
            handle.remove()

        # Outputs should be identical (deterministic with do_sample=False)
        assert output1 == output2, "Hook should not change model output"
        assert len(captured) > 0, "Hook should have captured activations"

        print(f"\nCaptured {len(captured)} activation shapes")
        print(f"Output consistency verified: '{output1[:50]}...'")


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
