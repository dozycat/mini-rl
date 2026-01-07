"""Test script to verify Mini-RL framework components."""

import torch
import sys


def test_tokenizer():
    """Test character tokenizer."""
    print("Testing Tokenizer...")
    from tokenizer import CharTokenizer

    tokenizer = CharTokenizer()
    assert tokenizer.vocab_size == 260, f"Expected 260, got {tokenizer.vocab_size}"

    # Test encode/decode
    text = "Hello, World!"
    encoded = tokenizer.encode(text, add_bos=True, add_eos=True)
    decoded = tokenizer.decode(encoded, skip_special_tokens=True)
    assert decoded == text, f"Mismatch: {decoded} != {text}"

    # Test batch encoding
    texts = ["Hello", "World"]
    batch_encoded = tokenizer.batch_encode(texts, padding=True)
    assert len(batch_encoded) == 2
    assert len(batch_encoded[0]) == len(batch_encoded[1])  # Same length due to padding

    print("  Tokenizer tests passed!")
    return True


def test_model():
    """Test transformer model."""
    print("Testing Model...")
    from config import ModelConfig
    from model import create_model

    config = ModelConfig(
        vocab_size=260,
        d_model=64,  # Smaller for testing
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=64
    )

    model = create_model(config)
    num_params = model.count_parameters()
    print(f"  Test model has {num_params:,} parameters")

    # Test forward pass
    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, 260, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)

    logits, loss = model(input_ids, attention_mask)
    assert logits.shape == (batch_size, seq_len, 260)

    # Test with labels
    labels = input_ids.clone()
    logits, loss = model(input_ids, attention_mask, labels)
    assert loss is not None
    assert loss.item() > 0

    # Test generation
    prompt = torch.randint(0, 260, (1, 5))
    generated = model.generate(prompt, max_new_tokens=10)
    assert generated.shape[1] == 15  # 5 prompt + 10 new

    print("  Model tests passed!")
    return True


def test_data_loading():
    """Test data loading utilities."""
    print("Testing Data Loading...")
    from tokenizer import CharTokenizer
    from data import create_preference_dataloader, create_grpo_dataloader

    tokenizer = CharTokenizer()

    # Test preference dataloader
    dpo_loader = create_preference_dataloader(
        "data/dpo_sample.jsonl",
        tokenizer,
        batch_size=2,
        max_length=128
    )
    batch = next(iter(dpo_loader))
    assert "chosen_ids" in batch
    assert "rejected_ids" in batch
    assert "prompt_lengths" in batch
    print(f"  DPO batch shapes: chosen={batch['chosen_ids'].shape}, rejected={batch['rejected_ids'].shape}")

    # Test GRPO dataloader
    grpo_loader = create_grpo_dataloader(
        "data/grpo_sample.jsonl",
        tokenizer,
        batch_size=2,
        max_length=128
    )
    batch = next(iter(grpo_loader))
    assert "prompt_ids" in batch
    assert "response_ids_list" in batch
    assert "rewards" in batch
    print(f"  GRPO batch: {len(batch['response_ids_list'])} items")

    print("  Data loading tests passed!")
    return True


def test_dpo_trainer():
    """Test DPO trainer."""
    print("Testing DPO Trainer...")
    from config import ModelConfig, DPOConfig
    from model import create_model
    from tokenizer import CharTokenizer
    from dpo_trainer import DPOTrainer
    from data import create_preference_dataloader

    # Small model for testing
    model_config = ModelConfig(
        vocab_size=260,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128
    )
    model = create_model(model_config)
    tokenizer = CharTokenizer()

    train_config = DPOConfig(
        lr=1e-4,
        batch_size=2,
        epochs=1,
        log_every=1,
        save_every=0,
        device="cpu"
    )

    trainer = DPOTrainer(model, tokenizer, train_config)

    # Create dataloader
    dataloader = create_preference_dataloader(
        "data/dpo_sample.jsonl",
        tokenizer,
        batch_size=2,
        max_length=128
    )

    # Test single training step
    batch = next(iter(dataloader))
    metrics = trainer.train_step(batch)
    assert "loss" in metrics
    assert "accuracy" in metrics
    print(f"  DPO step: loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.4f}")

    print("  DPO trainer tests passed!")
    return True


def test_grpo_trainer():
    """Test GRPO trainer."""
    print("Testing GRPO Trainer...")
    from config import ModelConfig, GRPOConfig
    from model import create_model
    from tokenizer import CharTokenizer
    from grpo_trainer import GRPOTrainer
    from data import create_grpo_dataloader

    # Small model for testing
    model_config = ModelConfig(
        vocab_size=260,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128
    )
    model = create_model(model_config)
    tokenizer = CharTokenizer()

    train_config = GRPOConfig(
        lr=1e-4,
        batch_size=1,
        epochs=1,
        log_every=1,
        save_every=0,
        device="cpu",
        group_size=4
    )

    trainer = GRPOTrainer(model, tokenizer, train_config)

    # Create dataloader
    dataloader = create_grpo_dataloader(
        "data/grpo_sample.jsonl",
        tokenizer,
        batch_size=1,
        max_length=128
    )

    # Test single training step
    batch = next(iter(dataloader))
    prompt_ids = batch["prompt_ids"][0]
    response_ids_list = batch["response_ids_list"][0]
    rewards = batch["rewards"][0]
    prompt_length = batch["prompt_lengths"][0].item()

    metrics = trainer.train_step_offline(
        prompt_ids, response_ids_list, rewards, prompt_length
    )
    assert "loss" in metrics
    assert "reward_mean" in metrics
    print(f"  GRPO step: loss={metrics['loss']:.4f}, reward={metrics['reward_mean']:.4f}")

    print("  GRPO trainer tests passed!")
    return True


def test_full_model_params():
    """Test that full model has approximately 1M parameters."""
    print("Testing Full Model Size...")
    from config import ModelConfig
    from model import create_model

    config = ModelConfig()  # Default config
    model = create_model(config)
    num_params = model.count_parameters()

    print(f"  Full model has {num_params:,} parameters")
    assert 500_000 < num_params < 1_500_000, f"Expected ~1M params, got {num_params}"

    print("  Full model size test passed!")
    return True


def main():
    """Run all tests."""
    print("=" * 50)
    print("Mini-RL Framework Tests")
    print("=" * 50)

    tests = [
        test_tokenizer,
        test_model,
        test_data_loading,
        test_dpo_trainer,
        test_grpo_trainer,
        test_full_model_params
    ]

    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append(False)
        print()

    print("=" * 50)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("All tests passed!")
        return 0
    else:
        print("Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
