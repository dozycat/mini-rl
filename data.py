"""Data loading utilities for Mini-RL framework."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer


class PreferenceDataset(Dataset):
    """Dataset for DPO training with preference pairs."""

    def __init__(
        self,
        data_path: str,
        tokenizer: CharTokenizer,
        max_length: int = 512
    ):
        """
        Initialize preference dataset.

        Args:
            data_path: Path to JSONL file with preference data
            tokenizer: Character tokenizer
            max_length: Maximum sequence length

        Expected JSONL format:
            {"prompt": "...", "chosen": "...", "rejected": "..."}
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]

        # Combine prompt with response
        chosen_text = item["prompt"] + item["chosen"]
        rejected_text = item["prompt"] + item["rejected"]

        # Encode texts
        chosen_ids = self.tokenizer.encode(
            chosen_text,
            add_bos=True,
            add_eos=True,
            max_length=self.max_length,
            truncation=True
        )
        rejected_ids = self.tokenizer.encode(
            rejected_text,
            add_bos=True,
            add_eos=True,
            max_length=self.max_length,
            truncation=True
        )

        # Encode prompt only to know where response starts
        prompt_ids = self.tokenizer.encode(
            item["prompt"],
            add_bos=True,
            add_eos=False,
            max_length=self.max_length,
            truncation=True
        )
        prompt_length = len(prompt_ids)

        return {
            "chosen_ids": torch.tensor(chosen_ids, dtype=torch.long),
            "rejected_ids": torch.tensor(rejected_ids, dtype=torch.long),
            "prompt_length": prompt_length
        }


class GRPODataset(Dataset):
    """Dataset for GRPO training with grouped responses and rewards."""

    def __init__(
        self,
        data_path: str,
        tokenizer: CharTokenizer,
        max_length: int = 512
    ):
        """
        Initialize GRPO dataset.

        Args:
            data_path: Path to JSONL file with GRPO data
            tokenizer: Character tokenizer
            max_length: Maximum sequence length

        Expected JSONL format:
            {"prompt": "...", "responses": ["...", "..."], "rewards": [0.8, 0.2]}
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        item = self.data[idx]
        prompt = item["prompt"]
        responses = item["responses"]
        rewards = item["rewards"]

        # Encode prompt
        prompt_ids = self.tokenizer.encode(
            prompt,
            add_bos=True,
            add_eos=False,
            max_length=self.max_length // 2,
            truncation=True
        )

        # Encode each response
        response_ids_list = []
        for response in responses:
            full_text = prompt + response
            ids = self.tokenizer.encode(
                full_text,
                add_bos=True,
                add_eos=True,
                max_length=self.max_length,
                truncation=True
            )
            response_ids_list.append(torch.tensor(ids, dtype=torch.long))

        return {
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
            "response_ids_list": response_ids_list,
            "rewards": torch.tensor(rewards, dtype=torch.float),
            "prompt_length": len(prompt_ids)
        }


class PromptDataset(Dataset):
    """Dataset containing only prompts for online GRPO generation."""

    def __init__(
        self,
        data_path: str,
        tokenizer: CharTokenizer,
        max_length: int = 256
    ):
        """
        Initialize prompt dataset.

        Args:
            data_path: Path to JSONL file with prompts
            tokenizer: Character tokenizer
            max_length: Maximum prompt length

        Expected JSONL format:
            {"prompt": "..."}
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    self.data.append(item["prompt"])

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prompt = self.data[idx]
        prompt_ids = self.tokenizer.encode(
            prompt,
            add_bos=True,
            add_eos=False,
            max_length=self.max_length,
            truncation=True
        )
        return {
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
            "prompt_text": prompt
        }


def collate_preference(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate function for preference dataset."""
    # Pad sequences to same length
    max_chosen_len = max(item["chosen_ids"].size(0) for item in batch)
    max_rejected_len = max(item["rejected_ids"].size(0) for item in batch)

    chosen_ids = []
    chosen_masks = []
    rejected_ids = []
    rejected_masks = []
    prompt_lengths = []

    pad_id = 0  # Padding token ID

    for item in batch:
        # Pad chosen
        chosen = item["chosen_ids"]
        chosen_pad = torch.cat([
            chosen,
            torch.full((max_chosen_len - chosen.size(0),), pad_id, dtype=torch.long)
        ])
        chosen_mask = torch.cat([
            torch.ones(chosen.size(0), dtype=torch.long),
            torch.zeros(max_chosen_len - chosen.size(0), dtype=torch.long)
        ])
        chosen_ids.append(chosen_pad)
        chosen_masks.append(chosen_mask)

        # Pad rejected
        rejected = item["rejected_ids"]
        rejected_pad = torch.cat([
            rejected,
            torch.full((max_rejected_len - rejected.size(0),), pad_id, dtype=torch.long)
        ])
        rejected_mask = torch.cat([
            torch.ones(rejected.size(0), dtype=torch.long),
            torch.zeros(max_rejected_len - rejected.size(0), dtype=torch.long)
        ])
        rejected_ids.append(rejected_pad)
        rejected_masks.append(rejected_mask)

        prompt_lengths.append(item["prompt_length"])

    return {
        "chosen_ids": torch.stack(chosen_ids),
        "chosen_mask": torch.stack(chosen_masks),
        "rejected_ids": torch.stack(rejected_ids),
        "rejected_mask": torch.stack(rejected_masks),
        "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long)
    }


def collate_grpo(batch: List[Dict]) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
    """Collate function for GRPO dataset."""
    # For GRPO, we keep variable-length responses as lists
    prompt_ids = []
    all_response_ids = []
    all_rewards = []
    prompt_lengths = []

    max_prompt_len = max(item["prompt_ids"].size(0) for item in batch)
    pad_id = 0

    for item in batch:
        # Pad prompt
        prompt = item["prompt_ids"]
        prompt_pad = torch.cat([
            prompt,
            torch.full((max_prompt_len - prompt.size(0),), pad_id, dtype=torch.long)
        ])
        prompt_ids.append(prompt_pad)

        # Keep response lists
        all_response_ids.append(item["response_ids_list"])
        all_rewards.append(item["rewards"])
        prompt_lengths.append(item["prompt_length"])

    return {
        "prompt_ids": torch.stack(prompt_ids),
        "response_ids_list": all_response_ids,
        "rewards": all_rewards,
        "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long)
    }


def collate_prompt(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate function for prompt dataset."""
    max_len = max(item["prompt_ids"].size(0) for item in batch)
    pad_id = 0

    prompt_ids = []
    prompt_masks = []
    prompt_texts = []

    for item in batch:
        prompt = item["prompt_ids"]
        prompt_pad = torch.cat([
            prompt,
            torch.full((max_len - prompt.size(0),), pad_id, dtype=torch.long)
        ])
        prompt_mask = torch.cat([
            torch.ones(prompt.size(0), dtype=torch.long),
            torch.zeros(max_len - prompt.size(0), dtype=torch.long)
        ])
        prompt_ids.append(prompt_pad)
        prompt_masks.append(prompt_mask)
        prompt_texts.append(item["prompt_text"])

    return {
        "prompt_ids": torch.stack(prompt_ids),
        "prompt_mask": torch.stack(prompt_masks),
        "prompt_texts": prompt_texts
    }


def create_preference_dataloader(
    data_path: str,
    tokenizer: CharTokenizer,
    batch_size: int = 8,
    max_length: int = 512,
    shuffle: bool = True
) -> DataLoader:
    """Create DataLoader for DPO preference training."""
    dataset = PreferenceDataset(data_path, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_preference
    )


def create_grpo_dataloader(
    data_path: str,
    tokenizer: CharTokenizer,
    batch_size: int = 4,
    max_length: int = 512,
    shuffle: bool = True
) -> DataLoader:
    """Create DataLoader for offline GRPO training."""
    dataset = GRPODataset(data_path, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_grpo
    )


def create_prompt_dataloader(
    data_path: str,
    tokenizer: CharTokenizer,
    batch_size: int = 8,
    max_length: int = 256,
    shuffle: bool = True
) -> DataLoader:
    """Create DataLoader for online GRPO (prompts only)."""
    dataset = PromptDataset(data_path, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_prompt
    )
