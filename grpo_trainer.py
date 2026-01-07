"""GRPO (Group Relative Policy Optimization) Trainer for Mini-RL framework.

GRPO is the reinforcement learning algorithm used in DeepSeek-R1.
It eliminates the need for a critic model by computing advantages
relative to the group mean reward.
"""

import copy
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config import GRPOConfig, ModelConfig
from model import MiniTransformer
from tokenizer import CharTokenizer
from data import create_grpo_dataloader, create_prompt_dataloader
from logger import TrainingLogger, create_logger


class GRPOTrainer:
    """Trainer for Group Relative Policy Optimization."""

    def __init__(
        self,
        model: MiniTransformer,
        tokenizer: CharTokenizer,
        config: GRPOConfig,
        reward_fn: Optional[Callable[[str, str], float]] = None
    ):
        """
        Initialize GRPO trainer.

        Args:
            model: Policy model to train
            tokenizer: Character tokenizer
            config: GRPO training configuration
            reward_fn: Optional reward function for online GRPO
                       Signature: reward_fn(prompt, response) -> float
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device(config.device)
        self.reward_fn = reward_fn

        # Move model to device
        self.model.to(self.device)

        # Create reference model (frozen copy)
        self.reference_model = copy.deepcopy(model)
        self.reference_model.to(self.device)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

        # Store old policy log probs for PPO ratio
        self.old_log_probs = None

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )

        # Scheduler
        self.scheduler = None

        # Training state
        self.global_step = 0
        self.best_reward = float("-inf")

        # Initialize logger
        self.logger = create_logger(
            log_dir=config.log_dir,
            experiment_name=config.experiment_name or "grpo",
            enabled=config.enable_logging
        )
        if self.logger:
            self.logger.log_config(config)

    def compute_sequence_log_prob(
        self,
        model: MiniTransformer,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_length: int
    ) -> torch.Tensor:
        """
        Compute log probability of response tokens.

        Args:
            model: Model to use
            input_ids: [seq_len] token IDs
            attention_mask: [seq_len] attention mask
            prompt_length: Length of prompt (exclude from computation)

        Returns:
            log_prob: Scalar log probability of response
        """
        # Add batch dimension
        input_ids = input_ids.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)

        # Get per-token log probs
        token_log_probs = model.get_log_probs(input_ids, attention_mask)

        # Only consider response tokens
        response_log_probs = token_log_probs[0, prompt_length:]
        response_mask = attention_mask[0, prompt_length:].float()

        # Use mean log prob (more numerically stable than sum)
        num_tokens = response_mask.sum().clamp(min=1)
        return (response_log_probs * response_mask).sum() / num_tokens

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """
        Compute group-relative advantages.

        A_i = r_i - mean(r_group)
        Optionally normalize by std.

        Args:
            rewards: [group_size] rewards for each response

        Returns:
            advantages: [group_size] normalized advantages
        """
        # Group-relative advantage
        advantages = rewards - rewards.mean()

        # Optional normalization
        if self.config.normalize_advantages and rewards.numel() > 1:
            std = rewards.std()
            if std > 1e-8:
                advantages = advantages / (std + 1e-8)

        return advantages

    def grpo_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ref_log_probs: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute GRPO loss with clipping.

        L = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + kl_coef * KL

        Args:
            log_probs: Current policy log probs [group_size]
            old_log_probs: Old policy log probs [group_size]
            advantages: Group-relative advantages [group_size]
            ref_log_probs: Reference model log probs [group_size]

        Returns:
            loss: Scalar GRPO loss
            metrics: Dictionary of metrics
        """
        # Compute probability ratios with numerical stability
        log_ratios = log_probs - old_log_probs
        log_ratios = torch.clamp(log_ratios, -20.0, 20.0)  # Prevent overflow
        ratios = torch.exp(log_ratios)

        # Clipped surrogate objective
        surr1 = ratios * advantages
        surr2 = torch.clamp(
            ratios,
            1 - self.config.clip_eps,
            1 + self.config.clip_eps
        ) * advantages

        # Policy loss (negative because we maximize)
        policy_loss = -torch.min(surr1, surr2).mean()

        # KL divergence from reference (also clamped for stability)
        kl_div = (log_probs - ref_log_probs).mean()

        # Total loss
        loss = policy_loss + self.config.kl_coef * kl_div

        metrics = {
            "policy_loss": policy_loss.item(),
            "kl_div": kl_div.item(),
            "ratio_mean": ratios.mean().item(),
            "ratio_std": ratios.std().item() if ratios.numel() > 1 else 0.0
        }

        return loss, metrics

    def train_step_offline(
        self,
        prompt_ids: torch.Tensor,
        response_ids_list: List[torch.Tensor],
        rewards: torch.Tensor,
        prompt_length: int
    ) -> Dict[str, float]:
        """
        Training step for offline GRPO (pre-collected responses and rewards).

        Args:
            prompt_ids: [prompt_len] prompt token IDs
            response_ids_list: List of [seq_len] response token IDs
            rewards: [group_size] rewards for each response
            prompt_length: Length of prompt

        Returns:
            Dictionary of metrics
        """
        self.model.train()
        group_size = len(response_ids_list)

        # Compute advantages
        advantages = self.compute_advantages(rewards)

        # Compute log probs for all responses
        log_probs = []
        ref_log_probs = []
        old_log_probs = []

        for i, response_ids in enumerate(response_ids_list):
            response_ids = response_ids.to(self.device)
            seq_len = response_ids.size(0)
            attention_mask = torch.ones(seq_len, dtype=torch.long, device=self.device)

            # Current policy log prob
            lp = self.compute_sequence_log_prob(
                self.model, response_ids, attention_mask, prompt_length
            )
            log_probs.append(lp)

            # Reference model log prob
            with torch.no_grad():
                ref_lp = self.compute_sequence_log_prob(
                    self.reference_model, response_ids, attention_mask, prompt_length
                )
                ref_log_probs.append(ref_lp)

                # Old policy log prob (use current if first step)
                if self.old_log_probs is None or i >= len(self.old_log_probs):
                    old_log_probs.append(lp.detach())
                else:
                    old_log_probs.append(self.old_log_probs[i])

        log_probs = torch.stack(log_probs)
        ref_log_probs = torch.stack(ref_log_probs)
        old_log_probs = torch.stack(old_log_probs)
        advantages = advantages.to(self.device)

        # Compute loss
        loss, metrics = self.grpo_loss(log_probs, old_log_probs, advantages, ref_log_probs)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.config.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip
            )

        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        # Update old log probs
        self.old_log_probs = log_probs.detach()

        self.global_step += 1

        metrics["loss"] = loss.item()
        metrics["reward_mean"] = rewards.mean().item()
        metrics["reward_std"] = rewards.std().item() if rewards.numel() > 1 else 0.0
        metrics["advantage_mean"] = advantages.mean().item()
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]

        # Log metrics
        if self.logger:
            self.logger.log_scalars("train", metrics, self.global_step)
            self.logger.log_gradient_norm(self.model, self.global_step)

            # Optionally log detailed parameter stats
            if self.config.log_gradients or self.config.log_weights:
                self.logger.log_model_params(
                    self.model,
                    self.global_step,
                    log_gradients=self.config.log_gradients,
                    log_weights=self.config.log_weights
                )

        return metrics

    @torch.no_grad()
    def generate_responses(
        self,
        prompt_ids: torch.Tensor,
        num_responses: int
    ) -> List[Tuple[torch.Tensor, str]]:
        """
        Generate multiple responses for a prompt.

        Args:
            prompt_ids: [prompt_len] prompt token IDs
            num_responses: Number of responses to generate

        Returns:
            List of (token_ids, decoded_text) tuples
        """
        self.model.eval()
        responses = []

        prompt_ids = prompt_ids.unsqueeze(0).to(self.device)

        for _ in range(num_responses):
            # Generate with sampling
            output_ids = self.model.generate(
                prompt_ids,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                eos_token_id=self.tokenizer.eos_token_id
            )

            # Decode response (excluding prompt)
            full_ids = output_ids[0].cpu()
            response_text = self.tokenizer.decode(
                full_ids[prompt_ids.size(1):].tolist(),
                skip_special_tokens=True
            )

            responses.append((full_ids, response_text))

        return responses

    def train_step_online(
        self,
        prompt_ids: torch.Tensor,
        prompt_text: str
    ) -> Dict[str, float]:
        """
        Training step for online GRPO (generate responses, compute rewards, update).

        Args:
            prompt_ids: [prompt_len] prompt token IDs
            prompt_text: Original prompt text

        Returns:
            Dictionary of metrics
        """
        if self.reward_fn is None:
            raise ValueError("reward_fn must be provided for online GRPO")

        # Generate responses
        responses = self.generate_responses(prompt_ids, self.config.group_size)

        # Compute rewards
        rewards = []
        response_ids_list = []
        for full_ids, response_text in responses:
            reward = self.reward_fn(prompt_text, response_text)
            rewards.append(reward)
            response_ids_list.append(full_ids)

        rewards = torch.tensor(rewards, dtype=torch.float)

        # Train step
        prompt_length = prompt_ids.size(0)
        return self.train_step_offline(
            prompt_ids, response_ids_list, rewards, prompt_length
        )

    def train_offline(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None
    ) -> Dict[str, list]:
        """
        Run offline GRPO training (with pre-collected data).

        Args:
            train_dataloader: Training data loader (GRPO format)
            eval_dataloader: Optional evaluation data loader

        Returns:
            Training history
        """
        history = {
            "train_loss": [],
            "train_reward": [],
            "eval_reward": []
        }

        total_steps = len(train_dataloader) * self.config.epochs

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=self.config.lr * 0.1
        )

        for epoch in range(self.config.epochs):
            epoch_loss = 0.0
            epoch_reward = 0.0
            num_batches = 0

            for batch in train_dataloader:
                # Process each item in batch separately
                prompt_ids_batch = batch["prompt_ids"]
                response_ids_list_batch = batch["response_ids_list"]
                rewards_batch = batch["rewards"]
                prompt_lengths = batch["prompt_lengths"]

                batch_loss = 0.0
                batch_reward = 0.0

                for i in range(len(prompt_ids_batch)):
                    prompt_ids = prompt_ids_batch[i]
                    response_ids_list = response_ids_list_batch[i]
                    rewards = rewards_batch[i]
                    prompt_length = prompt_lengths[i].item()

                    metrics = self.train_step_offline(
                        prompt_ids, response_ids_list, rewards, prompt_length
                    )

                    batch_loss += metrics["loss"]
                    batch_reward += metrics["reward_mean"]

                batch_loss /= len(prompt_ids_batch)
                batch_reward /= len(prompt_ids_batch)

                epoch_loss += batch_loss
                epoch_reward += batch_reward
                num_batches += 1

                if self.global_step % self.config.log_every == 0:
                    print(
                        f"Epoch {epoch+1}/{self.config.epochs} | "
                        f"Step {self.global_step} | "
                        f"Loss: {batch_loss:.4f} | "
                        f"Reward: {batch_reward:.4f}"
                    )

                if self.config.save_every > 0 and self.global_step % self.config.save_every == 0:
                    self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")

            avg_loss = epoch_loss / num_batches
            avg_reward = epoch_reward / num_batches
            history["train_loss"].append(avg_loss)
            history["train_reward"].append(avg_reward)

            # Log epoch metrics
            if self.logger:
                self.logger.log_epoch(epoch + 1, {
                    "train_loss": avg_loss,
                    "train_reward": avg_reward
                }, self.global_step)

            print(f"\nEpoch {epoch+1} - Loss: {avg_loss:.4f}, Reward: {avg_reward:.4f}")

            if avg_reward > self.best_reward:
                self.best_reward = avg_reward
                self.save_checkpoint("best_model.pt")

        # Close logger
        if self.logger:
            self.logger.close()

        return history

    def train_online(
        self,
        prompt_dataloader: DataLoader,
        num_epochs: int = None
    ) -> Dict[str, list]:
        """
        Run online GRPO training (generate and score on the fly).

        Args:
            prompt_dataloader: Data loader with prompts only
            num_epochs: Number of epochs (defaults to config.epochs)

        Returns:
            Training history
        """
        if self.reward_fn is None:
            raise ValueError("reward_fn must be provided for online GRPO")

        num_epochs = num_epochs or self.config.epochs

        history = {
            "train_loss": [],
            "train_reward": []
        }

        total_steps = len(prompt_dataloader) * num_epochs

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=self.config.lr * 0.1
        )

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_reward = 0.0
            num_batches = 0

            for batch in prompt_dataloader:
                prompt_ids_batch = batch["prompt_ids"]
                prompt_texts = batch["prompt_texts"]

                batch_loss = 0.0
                batch_reward = 0.0

                for i in range(len(prompt_ids_batch)):
                    # Remove padding
                    prompt_mask = batch["prompt_mask"][i]
                    prompt_ids = prompt_ids_batch[i][prompt_mask.bool()].cpu()
                    prompt_text = prompt_texts[i]

                    metrics = self.train_step_online(prompt_ids, prompt_text)

                    batch_loss += metrics["loss"]
                    batch_reward += metrics["reward_mean"]

                batch_loss /= len(prompt_ids_batch)
                batch_reward /= len(prompt_ids_batch)

                epoch_loss += batch_loss
                epoch_reward += batch_reward
                num_batches += 1

                if self.global_step % self.config.log_every == 0:
                    print(
                        f"Epoch {epoch+1}/{num_epochs} | "
                        f"Step {self.global_step} | "
                        f"Loss: {batch_loss:.4f} | "
                        f"Reward: {batch_reward:.4f}"
                    )

            avg_loss = epoch_loss / num_batches
            avg_reward = epoch_reward / num_batches
            history["train_loss"].append(avg_loss)
            history["train_reward"].append(avg_reward)

            # Log epoch metrics
            if self.logger:
                self.logger.log_epoch(epoch + 1, {
                    "train_loss": avg_loss,
                    "train_reward": avg_reward
                }, self.global_step)

            print(f"\nEpoch {epoch+1} - Loss: {avg_loss:.4f}, Reward: {avg_reward:.4f}")

            if avg_reward > self.best_reward:
                self.best_reward = avg_reward
                self.save_checkpoint("best_model.pt")

        # Close logger
        if self.logger:
            self.logger.close()

        return history

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "model_config": self.model.config,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "global_step": self.global_step,
            "best_reward": self.best_reward
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_reward = checkpoint.get("best_reward", float("-inf"))
        if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Checkpoint loaded from {path}")

    def update_reference_model(self):
        """Update reference model to current policy (for iterative training)."""
        self.reference_model.load_state_dict(self.model.state_dict())
        for param in self.reference_model.parameters():
            param.requires_grad = False
        print("Reference model updated to current policy")
