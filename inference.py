"""Inference module for Mini-RL framework."""

import argparse
import sys
from typing import Optional

import torch

from config import ModelConfig
from model import MiniTransformer, create_model
from tokenizer import CharTokenizer


class InferenceEngine:
    """Engine for running inference with trained models."""

    def __init__(
        self,
        model: MiniTransformer,
        tokenizer: CharTokenizer,
        device: str = "cpu"
    ):
        """
        Initialize inference engine.

        Args:
            model: Trained transformer model
            tokenizer: Character tokenizer
            device: Device to run inference on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = "cpu"
    ) -> "InferenceEngine":
        """
        Load inference engine from checkpoint.

        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to run inference on

        Returns:
            InferenceEngine instance
        """
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Get model config from checkpoint if available
        if "model_config" in checkpoint:
            config = checkpoint["model_config"]
        else:
            config = ModelConfig()

        # Create model and load weights
        model = create_model(config)
        model.load_state_dict(checkpoint["model_state_dict"])

        tokenizer = CharTokenizer()

        return cls(model, tokenizer, device)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.1,
        stream: bool = False
    ) -> str:
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt text
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            repetition_penalty: Penalty for repeating tokens
            stream: Whether to stream output token by token

        Returns:
            Generated text (including prompt)
        """
        # Encode prompt
        input_ids = self.tokenizer.encode(
            prompt,
            add_bos=True,
            add_eos=False
        )
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        if stream:
            return self._generate_streaming(
                input_ids, max_new_tokens, temperature, top_k, top_p, repetition_penalty
            )
        else:
            # Generate all at once
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=self.tokenizer.eos_token_id
            )

            # Decode output
            output_text = self.tokenizer.decode(
                output_ids[0].tolist(),
                skip_special_tokens=True
            )

            return output_text

    def _generate_streaming(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        repetition_penalty: float
    ) -> str:
        """Generate with streaming output."""
        import torch.nn.functional as F

        generated = input_ids.clone()
        output_tokens = []

        for _ in range(max_new_tokens):
            # Get logits
            logits, _ = self.model(generated)
            next_token_logits = logits[:, -1, :]

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    next_token_logits[0, token_id] /= repetition_penalty

            # Apply temperature
            next_token_logits = next_token_logits / temperature

            # Top-k filtering
            if top_k is not None and top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float("-inf")

            # Top-p filtering
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                )
                next_token_logits[indices_to_remove] = float("-inf")

            # Sample
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Check for EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break

            # Append and print
            generated = torch.cat([generated, next_token], dim=1)
            token_char = self.tokenizer.decode([next_token.item()], skip_special_tokens=True)
            output_tokens.append(token_char)
            print(token_char, end="", flush=True)

        print()  # Newline at end

        # Return full generated text
        return self.tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)

    def chat(
        self,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9
    ):
        """
        Interactive chat mode.

        Args:
            max_new_tokens: Maximum tokens per response
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
        """
        print("Mini-RL Chat (type 'quit' to exit)")
        print("-" * 40)

        while True:
            try:
                user_input = input("\nYou: ").strip()
                if user_input.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                if not user_input:
                    continue

                print("\nModel: ", end="")
                response = self.generate(
                    user_input,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    stream=True
                )

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")


def main():
    """Main entry point for inference CLI."""
    parser = argparse.ArgumentParser(description="Mini-RL Inference")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Input prompt (if not provided, enters chat mode)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum new tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling parameter"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling parameter"
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Repetition penalty"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to run on (cpu or cuda)"
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream output token by token"
    )

    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    engine = InferenceEngine.from_checkpoint(args.checkpoint, args.device)
    print(f"Model loaded ({engine.model.count_parameters():,} parameters)")

    if args.prompt:
        # Single generation
        print(f"\nPrompt: {args.prompt}")
        print("\nGenerated:")
        output = engine.generate(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            stream=args.stream
        )
        if not args.stream:
            print(output)
    else:
        # Interactive chat
        engine.chat(
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p
        )


if __name__ == "__main__":
    main()
