"""Main training entry point for Mini-RL framework."""

import argparse
import json
import os
from pathlib import Path

import torch

from config import ModelConfig, DPOConfig, GRPOConfig
from model import create_model
from tokenizer import CharTokenizer
from data import create_preference_dataloader, create_grpo_dataloader
from dpo_trainer import DPOTrainer
from grpo_trainer import GRPOTrainer


def train_dpo(args):
    """Run DPO training."""
    print("=" * 50)
    print("DPO Training")
    print("=" * 50)

    # Initialize components
    tokenizer = CharTokenizer()

    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout
    )

    model = create_model(model_config)
    print(f"Model created with {model.count_parameters():,} parameters")

    # Load from checkpoint if provided
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from {args.checkpoint}")

    # Training config
    train_config = DPOConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        gradient_clip=args.gradient_clip,
        weight_decay=args.weight_decay,
        save_every=args.save_every,
        log_every=args.log_every,
        device=args.device,
        beta=args.beta,
        reference_free=args.reference_free,
        label_smoothing=args.label_smoothing,
        log_dir=args.log_dir,
        experiment_name=args.experiment_name,
        enable_logging=args.enable_logging,
        log_gradients=args.log_gradients,
        log_weights=args.log_weights
    )

    # Create data loaders
    train_dataloader = create_preference_dataloader(
        args.data,
        tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_seq_len,
        shuffle=True
    )
    print(f"Training data: {len(train_dataloader.dataset)} examples")

    eval_dataloader = None
    if args.eval_data:
        eval_dataloader = create_preference_dataloader(
            args.eval_data,
            tokenizer,
            batch_size=args.batch_size,
            max_length=args.max_seq_len,
            shuffle=False
        )
        print(f"Eval data: {len(eval_dataloader.dataset)} examples")

    # Initialize trainer
    trainer = DPOTrainer(model, tokenizer, train_config)

    # Train
    print("\nStarting training...")
    history = trainer.train(train_dataloader, eval_dataloader)

    # Save final model
    output_path = args.output or "dpo_model.pt"
    trainer.save_checkpoint(output_path)

    # Save training history
    history_path = Path(output_path).with_suffix(".json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")

    return history


def train_grpo(args):
    """Run GRPO training."""
    print("=" * 50)
    print("GRPO Training")
    print("=" * 50)

    # Initialize components
    tokenizer = CharTokenizer()

    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout
    )

    model = create_model(model_config)
    print(f"Model created with {model.count_parameters():,} parameters")

    # Load from checkpoint if provided
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from {args.checkpoint}")

    # Training config
    train_config = GRPOConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        gradient_clip=args.gradient_clip,
        weight_decay=args.weight_decay,
        save_every=args.save_every,
        log_every=args.log_every,
        device=args.device,
        group_size=args.group_size,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        normalize_advantages=args.normalize_advantages,
        log_dir=args.log_dir,
        experiment_name=args.experiment_name,
        enable_logging=args.enable_logging,
        log_gradients=args.log_gradients,
        log_weights=args.log_weights
    )

    # Create data loader
    train_dataloader = create_grpo_dataloader(
        args.data,
        tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_seq_len,
        shuffle=True
    )
    print(f"Training data: {len(train_dataloader.dataset)} examples")

    # Initialize trainer
    trainer = GRPOTrainer(model, tokenizer, train_config)

    # Train
    print("\nStarting training...")
    history = trainer.train_offline(train_dataloader)

    # Save final model
    output_path = args.output or "grpo_model.pt"
    trainer.save_checkpoint(output_path)

    # Save training history
    history_path = Path(output_path).with_suffix(".json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")

    return history


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Mini-RL Training Framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["dpo", "grpo"],
        help="Training mode: dpo or grpo"
    )

    # Data arguments
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to training data (JSONL format)"
    )
    parser.add_argument(
        "--eval-data",
        type=str,
        default=None,
        help="Path to evaluation data (JSONL format)"
    )

    # Model arguments (defaults give ~1M params)
    parser.add_argument("--d-model", type=int, default=128, help="Model dimension")
    parser.add_argument("--n-layers", type=int, default=4, help="Number of layers")
    parser.add_argument("--n-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--d-ff", type=int, default=512, help="Feed-forward dimension")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")

    # Training arguments
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--gradient-clip", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--save-every", type=int, default=1000, help="Save every N steps")
    parser.add_argument("--log-every", type=int, default=10, help="Log every N steps")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")

    # DPO-specific arguments
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta (KL coefficient)")
    parser.add_argument("--reference-free", action="store_true", help="Use reference-free DPO")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing")

    # GRPO-specific arguments
    parser.add_argument("--group-size", type=int, default=4, help="GRPO group size")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--kl-coef", type=float, default=0.01, help="KL coefficient")
    parser.add_argument("--normalize-advantages", action="store_true", help="Normalize advantages")

    # Checkpoint arguments
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to load checkpoint")
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint path")

    # Logging arguments
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for training logs")
    parser.add_argument("--experiment-name", type=str, default=None, help="Experiment name (auto-generated if not provided)")
    parser.add_argument("--no-logging", dest="enable_logging", action="store_false", help="Disable training logging")
    parser.add_argument("--log-gradients", action="store_true", help="Log gradient histograms (slower)")
    parser.add_argument("--log-weights", action="store_true", help="Log weight histograms (slower)")
    parser.set_defaults(enable_logging=True)

    args = parser.parse_args()

    # Validate data file exists
    if not os.path.exists(args.data):
        print(f"Error: Data file not found: {args.data}")
        return

    # Run training
    if args.mode == "dpo":
        train_dpo(args)
    elif args.mode == "grpo":
        train_grpo(args)


if __name__ == "__main__":
    main()
