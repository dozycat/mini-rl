"""DPO (Direct Preference Optimization) Trainer for Mini-RL framework."""

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config import DPOConfig, ModelConfig
from model import MiniTransformer
from tokenizer import CharTokenizer
from data import create_preference_dataloader
from logger import TrainingLogger, create_logger


class DPOTrainer:
    """Trainer for Direct Preference Optimization."""

    def __init__(
        self,
        model: MiniTransformer,
        tokenizer: CharTokenizer,
        config: DPOConfig,
        reference_model: Optional[MiniTransformer] = None
    ):
        """
        Initialize DPO trainer.

        Args:
            model: Policy model to train
            tokenizer: Character tokenizer
            config: DPO training configuration
            reference_model: Reference model (if None, creates a copy of model)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device(config.device)

        # Move model to device
        self.model.to(self.device)

        # Create or use reference model
        if config.reference_free:
            self.reference_model = None
        elif reference_model is not None:
            self.reference_model = reference_model
            self.reference_model.to(self.device)
            self.reference_model.eval()
        else:
            # Create a frozen copy of the initial model
            self.reference_model = copy.deepcopy(model)
            self.reference_model.to(self.device)
            self.reference_model.eval()
            for param in self.reference_model.parameters():
                param.requires_grad = False

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )

        # Scheduler (will be set up per epoch)
        self.scheduler = None

        # Training state
        self.global_step = 0
        self.best_loss = float("inf")

        # Initialize logger
        self.logger = create_logger(
            log_dir=config.log_dir,
            experiment_name=config.experiment_name or "dpo",
            enabled=config.enable_logging
        )
        if self.logger:
            self.logger.log_config(config)

    def compute_log_probs(
        self,
        model: MiniTransformer,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute log probabilities for response tokens only.

        Args:
            model: The model to compute log probs with
            input_ids: [batch, seq_len] token IDs
            attention_mask: [batch, seq_len] attention mask
            prompt_lengths: [batch] length of prompts (to exclude from loss)

        Returns:
            log_probs: [batch] total log probability of response
        """
        # Get per-token log probs
        token_log_probs = model.get_log_probs(input_ids, attention_mask)

        # Create mask for response tokens only (exclude prompt)
        batch_size, seq_len = input_ids.shape
        response_mask = torch.zeros_like(attention_mask, dtype=torch.float)

        for i in range(batch_size):
            prompt_len = prompt_lengths[i].item()
            response_mask[i, prompt_len:] = attention_mask[i, prompt_len:].float()

        # Sum log probs over response tokens
        masked_log_probs = token_log_probs * response_mask
        sequence_log_probs = masked_log_probs.sum(dim=-1)

        return sequence_log_probs

    def dpo_loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute DPO loss.

        DPO loss = -log(sigmoid(beta * (log_pi(chosen) - log_pi(rejected)
                                        - log_ref(chosen) + log_ref(rejected))))

        Args:
            policy_chosen_logps: Log probs of chosen responses under policy
            policy_rejected_logps: Log probs of rejected responses under policy
            reference_chosen_logps: Log probs of chosen responses under reference
            reference_rejected_logps: Log probs of rejected responses under reference

        Returns:
            loss: Scalar DPO loss
            chosen_rewards: Implicit rewards for chosen
            rejected_rewards: Implicit rewards for rejected
        """
        # Compute log ratios
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps

        # DPO implicit rewards
        logits = self.config.beta * (pi_logratios - ref_logratios)

        # Compute loss with optional label smoothing
        if self.config.label_smoothing > 0:
            # Soft labels: (1 - label_smoothing) for chosen, label_smoothing for rejected
            losses = (
                -F.logsigmoid(logits) * (1 - self.config.label_smoothing)
                - F.logsigmoid(-logits) * self.config.label_smoothing
            )
        else:
            losses = -F.logsigmoid(logits)

        loss = losses.mean()

        # Compute implicit rewards for logging
        chosen_rewards = self.config.beta * (policy_chosen_logps - reference_chosen_logps)
        rejected_rewards = self.config.beta * (policy_rejected_logps - reference_rejected_logps)

        return loss, chosen_rewards.mean(), rejected_rewards.mean()

    def dpo_loss_reference_free(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reference-free DPO loss (simpler variant).

        Args:
            policy_chosen_logps: Log probs of chosen responses under policy
            policy_rejected_logps: Log probs of rejected responses under policy

        Returns:
            loss: Scalar loss
        """
        logits = self.config.beta * (policy_chosen_logps - policy_rejected_logps)
        loss = -F.logsigmoid(logits).mean()
        return loss

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Perform single training step.

        Args:
            batch: Batch from preference dataloader

        Returns:
            Dictionary of metrics
        """
        self.model.train()

        # Move batch to device
        chosen_ids = batch["chosen_ids"].to(self.device)
        chosen_mask = batch["chosen_mask"].to(self.device)
        rejected_ids = batch["rejected_ids"].to(self.device)
        rejected_mask = batch["rejected_mask"].to(self.device)
        prompt_lengths = batch["prompt_lengths"].to(self.device)

        # Compute policy log probs
        policy_chosen_logps = self.compute_log_probs(
            self.model, chosen_ids, chosen_mask, prompt_lengths
        )
        policy_rejected_logps = self.compute_log_probs(
            self.model, rejected_ids, rejected_mask, prompt_lengths
        )

        if self.config.reference_free:
            # Reference-free variant
            loss = self.dpo_loss_reference_free(
                policy_chosen_logps, policy_rejected_logps
            )
            chosen_rewards = policy_chosen_logps.mean()
            rejected_rewards = policy_rejected_logps.mean()
        else:
            # Standard DPO with reference model
            with torch.no_grad():
                reference_chosen_logps = self.compute_log_probs(
                    self.reference_model, chosen_ids, chosen_mask, prompt_lengths
                )
                reference_rejected_logps = self.compute_log_probs(
                    self.reference_model, rejected_ids, rejected_mask, prompt_lengths
                )

            loss, chosen_rewards, rejected_rewards = self.dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps
            )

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

        self.global_step += 1

        # Compute accuracy
        with torch.no_grad():
            accuracy = (policy_chosen_logps > policy_rejected_logps).float().mean()

        metrics = {
            "loss": loss.item(),
            "chosen_rewards": chosen_rewards.item(),
            "rejected_rewards": rejected_rewards.item(),
            "reward_margin": (chosen_rewards - rejected_rewards).item(),
            "accuracy": accuracy.item(),
            "lr": self.optimizer.param_groups[0]["lr"]
        }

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

    def train(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None
    ) -> Dict[str, list]:
        """
        Run full training loop.

        Args:
            train_dataloader: Training data loader
            eval_dataloader: Optional evaluation data loader

        Returns:
            Dictionary of training history
        """
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "eval_loss": [],
            "eval_accuracy": []
        }

        total_steps = len(train_dataloader) * self.config.epochs

        # Set up scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=self.config.lr * 0.1
        )

        for epoch in range(self.config.epochs):
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(train_dataloader):
                metrics = self.train_step(batch)

                epoch_loss += metrics["loss"]
                epoch_accuracy += metrics["accuracy"]
                num_batches += 1

                # Logging
                if self.global_step % self.config.log_every == 0:
                    print(
                        f"Epoch {epoch+1}/{self.config.epochs} | "
                        f"Step {self.global_step} | "
                        f"Loss: {metrics['loss']:.4f} | "
                        f"Acc: {metrics['accuracy']:.4f} | "
                        f"LR: {metrics['lr']:.2e}"
                    )

                # Checkpoint saving
                if self.config.save_every > 0 and self.global_step % self.config.save_every == 0:
                    self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")

            # Epoch metrics
            avg_loss = epoch_loss / num_batches
            avg_accuracy = epoch_accuracy / num_batches
            history["train_loss"].append(avg_loss)
            history["train_accuracy"].append(avg_accuracy)

            # Log epoch metrics
            if self.logger:
                self.logger.log_epoch(epoch + 1, {
                    "train_loss": avg_loss,
                    "train_accuracy": avg_accuracy
                }, self.global_step)

            print(f"\nEpoch {epoch+1} complete - Avg Loss: {avg_loss:.4f}, Avg Acc: {avg_accuracy:.4f}")

            # Evaluation
            if eval_dataloader is not None:
                eval_metrics = self.evaluate(eval_dataloader)
                history["eval_loss"].append(eval_metrics["loss"])
                history["eval_accuracy"].append(eval_metrics["accuracy"])
                print(f"Eval - Loss: {eval_metrics['loss']:.4f}, Acc: {eval_metrics['accuracy']:.4f}\n")

                # Log eval metrics
                if self.logger:
                    self.logger.log_scalars("eval", eval_metrics, self.global_step)

                # Save best model
                if eval_metrics["loss"] < self.best_loss:
                    self.best_loss = eval_metrics["loss"]
                    self.save_checkpoint("best_model.pt")

        # Close logger
        if self.logger:
            self.logger.close()

        return history

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on a dataset.

        Args:
            dataloader: Evaluation data loader

        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0

        for batch in dataloader:
            chosen_ids = batch["chosen_ids"].to(self.device)
            chosen_mask = batch["chosen_mask"].to(self.device)
            rejected_ids = batch["rejected_ids"].to(self.device)
            rejected_mask = batch["rejected_mask"].to(self.device)
            prompt_lengths = batch["prompt_lengths"].to(self.device)

            # Compute log probs
            policy_chosen_logps = self.compute_log_probs(
                self.model, chosen_ids, chosen_mask, prompt_lengths
            )
            policy_rejected_logps = self.compute_log_probs(
                self.model, rejected_ids, rejected_mask, prompt_lengths
            )

            if self.config.reference_free:
                loss = self.dpo_loss_reference_free(
                    policy_chosen_logps, policy_rejected_logps
                )
            else:
                reference_chosen_logps = self.compute_log_probs(
                    self.reference_model, chosen_ids, chosen_mask, prompt_lengths
                )
                reference_rejected_logps = self.compute_log_probs(
                    self.reference_model, rejected_ids, rejected_mask, prompt_lengths
                )
                loss, _, _ = self.dpo_loss(
                    policy_chosen_logps,
                    policy_rejected_logps,
                    reference_chosen_logps,
                    reference_rejected_logps
                )

            accuracy = (policy_chosen_logps > policy_rejected_logps).float().mean()

            total_loss += loss.item()
            total_accuracy += accuracy.item()
            num_batches += 1

        return {
            "loss": total_loss / num_batches,
            "accuracy": total_accuracy / num_batches
        }

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "model_config": self.model.config,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "global_step": self.global_step,
            "best_loss": self.best_loss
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
        self.best_loss = checkpoint["best_loss"]
        if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Checkpoint loaded from {path}")
