"""Character-level tokenizer for Mini-RL framework."""

from typing import List, Optional, Union


class CharTokenizer:
    """Simple character-level tokenizer with special tokens."""

    # Special token definitions
    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    def __init__(self):
        # Special tokens get IDs 0-3
        self.special_tokens = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN]

        # Build vocabulary: special tokens + 256 ASCII characters
        self.vocab = {token: i for i, token in enumerate(self.special_tokens)}
        for i in range(256):
            self.vocab[chr(i)] = len(self.special_tokens) + i

        # Inverse vocabulary for decoding
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

        # Store special token IDs
        self.pad_token_id = self.vocab[self.PAD_TOKEN]
        self.bos_token_id = self.vocab[self.BOS_TOKEN]
        self.eos_token_id = self.vocab[self.EOS_TOKEN]
        self.unk_token_id = self.vocab[self.UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        """Returns the vocabulary size."""
        return len(self.vocab)

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = True
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text string
            add_bos: Whether to add BOS token at start
            add_eos: Whether to add EOS token at end
            max_length: Maximum sequence length (including special tokens)
            padding: Whether to pad to max_length
            truncation: Whether to truncate to max_length

        Returns:
            List of token IDs
        """
        tokens = []

        if add_bos:
            tokens.append(self.bos_token_id)

        for char in text:
            if char in self.vocab:
                tokens.append(self.vocab[char])
            else:
                # Handle characters outside ASCII range
                tokens.append(self.unk_token_id)

        if add_eos:
            tokens.append(self.eos_token_id)

        # Handle truncation
        if truncation and max_length is not None and len(tokens) > max_length:
            tokens = tokens[:max_length]
            # Ensure EOS is at the end if we added it
            if add_eos and tokens[-1] != self.eos_token_id:
                tokens[-1] = self.eos_token_id

        # Handle padding
        if padding and max_length is not None:
            tokens = tokens + [self.pad_token_id] * (max_length - len(tokens))

        return tokens

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        """
        Decode token IDs back to text.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens in output

        Returns:
            Decoded text string
        """
        chars = []
        special_ids = {self.pad_token_id, self.bos_token_id, self.eos_token_id, self.unk_token_id}

        for token_id in token_ids:
            if skip_special_tokens and token_id in special_ids:
                continue
            if token_id in self.inv_vocab:
                char = self.inv_vocab[token_id]
                if char not in self.special_tokens:
                    chars.append(char)
            # Silently skip invalid token IDs

        return "".join(chars)

    def batch_encode(
        self,
        texts: List[str],
        add_bos: bool = True,
        add_eos: bool = True,
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True
    ) -> List[List[int]]:
        """
        Encode a batch of texts.

        Args:
            texts: List of input text strings
            add_bos: Whether to add BOS token at start
            add_eos: Whether to add EOS token at end
            max_length: Maximum sequence length
            padding: Whether to pad to max_length (or longest in batch)
            truncation: Whether to truncate to max_length

        Returns:
            List of token ID lists
        """
        encoded = [
            self.encode(text, add_bos, add_eos, max_length, padding=False, truncation=truncation)
            for text in texts
        ]

        if padding:
            # Pad to max_length or longest sequence in batch
            target_length = max_length if max_length else max(len(seq) for seq in encoded)
            encoded = [
                seq + [self.pad_token_id] * (target_length - len(seq))
                for seq in encoded
            ]

        return encoded

    def batch_decode(
        self,
        batch_token_ids: List[List[int]],
        skip_special_tokens: bool = True
    ) -> List[str]:
        """
        Decode a batch of token ID lists.

        Args:
            batch_token_ids: List of token ID lists
            skip_special_tokens: Whether to skip special tokens

        Returns:
            List of decoded text strings
        """
        return [self.decode(token_ids, skip_special_tokens) for token_ids in batch_token_ids]

    def __call__(
        self,
        text: Union[str, List[str]],
        **kwargs
    ) -> Union[List[int], List[List[int]]]:
        """Convenience method for encoding."""
        if isinstance(text, str):
            return self.encode(text, **kwargs)
        return self.batch_encode(text, **kwargs)
