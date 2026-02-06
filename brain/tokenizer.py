"""
Custom BPE Tokenizer for the AutoLearn brain.

Built from scratch - trains byte-pair encoding on a corpus,
supports encoding/decoding, vocabulary extension, and serialization.
"""

import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import BrainConfig, SPECIAL_TOKENS, SPECIAL_TOKENS_REVERSE

logger = logging.getLogger(__name__)


class BPETokenizer:
    """Custom Byte-Pair Encoding tokenizer supporting natural language and code."""

    def __init__(self, config: BrainConfig = None):
        self.config = config or BrainConfig()

        # Vocabulary: token_str -> token_id
        self.vocab: Dict[str, int] = {}
        # Reverse vocabulary: token_id -> token_str
        self.inverse_vocab: Dict[int, str] = {}
        # Ordered list of BPE merge rules: (token_a, token_b)
        self.merges: List[Tuple[str, str]] = []
        # Merge priority lookup: (token_a, token_b) -> rank
        self.merge_ranks: Dict[Tuple[str, str], int] = {}

        # Special tokens
        self.special_tokens = dict(SPECIAL_TOKENS)
        self.special_tokens_reverse = dict(SPECIAL_TOKENS_REVERSE)

        # Pre-tokenization regex (splits on whitespace, punctuation, numbers, code tokens)
        self.pre_tokenize_pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""
        )

        self._initialized = False

    def _initialize_base_vocab(self):
        """Initialize vocabulary with special tokens + byte-level tokens."""
        self.vocab = {}
        self.inverse_vocab = {}

        # Add special tokens (IDs 0-31)
        for token, idx in self.special_tokens.items():
            self.vocab[token] = idx
            self.inverse_vocab[idx] = token

        # Add byte-level tokens (IDs 32-287, covering all 256 bytes)
        for i in range(256):
            token = self._byte_to_token(i)
            idx = i + self.config.n_special_tokens  # offset by special token count
            self.vocab[token] = idx
            self.inverse_vocab[idx] = token

    @staticmethod
    def _byte_to_token(b: int) -> str:
        """Convert a byte value to its token string representation."""
        if 33 <= b <= 126 and b != 92:  # Printable ASCII except backslash
            return chr(b)
        return f"<0x{b:02X}>"

    @staticmethod
    def _token_to_byte(token: str) -> Optional[int]:
        """Convert a token string back to byte value."""
        if token.startswith("<0x") and token.endswith(">"):
            return int(token[3:-1], 16)
        if len(token) == 1:
            b = ord(token)
            if 33 <= b <= 126 and b != 92:
                return b
        return None

    def _pre_tokenize(self, text: str) -> List[str]:
        """Split text into pre-tokens before BPE."""
        return self.pre_tokenize_pattern.findall(text)

    def _text_to_byte_tokens(self, text: str) -> List[str]:
        """Convert text to sequence of byte-level tokens."""
        tokens = []
        for byte in text.encode("utf-8"):
            tokens.append(self._byte_to_token(byte))
        return tokens

    def _get_pairs(self, tokens: List[str]) -> Counter:
        """Count adjacent token pairs in a sequence."""
        pairs = Counter()
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i + 1])] += 1
        return pairs

    def _merge_pair(
        self, tokens: List[str], pair: Tuple[str, str]
    ) -> List[str]:
        """Merge all occurrences of a pair in a token sequence."""
        merged = pair[0] + pair[1]
        new_tokens = []
        i = 0
        while i < len(tokens):
            if (
                i < len(tokens) - 1
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]
            ):
                new_tokens.append(merged)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def train(self, corpus: List[str], target_vocab_size: Optional[int] = None):
        """
        Train BPE tokenizer on a text corpus.

        Args:
            corpus: List of text strings to train on.
            target_vocab_size: Target vocabulary size (default: config.vocab_size)
        """
        if target_vocab_size is None:
            target_vocab_size = self.config.vocab_size

        logger.info(f"Training BPE tokenizer (target vocab: {target_vocab_size})")

        # Initialize base vocabulary
        self._initialize_base_vocab()

        # Pre-tokenize entire corpus and convert to byte tokens
        word_freqs: Dict[tuple, int] = defaultdict(int)
        for text in corpus:
            pre_tokens = self._pre_tokenize(text)
            for word in pre_tokens:
                byte_tokens = tuple(self._text_to_byte_tokens(word))
                if byte_tokens:
                    word_freqs[byte_tokens] += 1

        # Current vocabulary size = special tokens + 256 byte tokens
        current_size = len(self.vocab)
        n_merges_needed = target_vocab_size - current_size

        logger.info(
            f"Base vocab: {current_size}, need {n_merges_needed} merges"
        )

        self.merges = []

        for merge_idx in range(n_merges_needed):
            # Count all pairs across all words
            pair_counts = Counter()
            for word_tokens, freq in word_freqs.items():
                for i in range(len(word_tokens) - 1):
                    pair = (word_tokens[i], word_tokens[i + 1])
                    pair_counts[pair] += freq

            if not pair_counts:
                break

            # Find most frequent pair
            best_pair = pair_counts.most_common(1)[0]
            pair, count = best_pair

            if count < self.config.min_bpe_frequency:
                break

            # Create merged token
            merged_token = pair[0] + pair[1]
            new_id = len(self.vocab)
            self.vocab[merged_token] = new_id
            self.inverse_vocab[new_id] = merged_token
            self.merges.append(pair)

            # Apply merge to all words
            new_word_freqs = {}
            for word_tokens, freq in word_freqs.items():
                new_tokens = tuple(
                    self._merge_pair(list(word_tokens), pair)
                )
                new_word_freqs[new_tokens] = (
                    new_word_freqs.get(new_tokens, 0) + freq
                )
            word_freqs = new_word_freqs

            if (merge_idx + 1) % 500 == 0:
                logger.info(
                    f"  Merge {merge_idx + 1}/{n_merges_needed}: "
                    f"'{pair[0]}' + '{pair[1]}' -> '{merged_token}' "
                    f"(count: {count})"
                )

        # Build merge rank lookup
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}

        self._initialized = True
        logger.info(
            f"BPE training complete: {len(self.vocab)} tokens, "
            f"{len(self.merges)} merges"
        )

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        if not self._initialized:
            raise RuntimeError("Tokenizer not trained. Call train() first.")

        # Check for special tokens in text
        token_ids = []
        remaining = text

        # Extract special tokens first
        special_pattern = re.compile(
            r"(\[(?:PAD|UNK|BOS|EOS|TASK|/TASK|CONTEXT|PLAN|/PLAN|"
            r"INTENT|/INTENT|LANG|/LANG|STEPS|/STEPS|STEP|/STEP|"
            r"CODE|/CODE|MEMORY|/MEMORY|SEP|"
            r"T:FILE_OP|T:SYS_CMD|T:PROGRAM|T:DATA|T:HARDWARE|"
            r"T:SELF_MOD|T:LEARN|T:COMM|T:SEARCH|T:INSTALL)\])"
        )

        parts = special_pattern.split(remaining)

        for part in parts:
            if part in self.special_tokens:
                token_ids.append(self.special_tokens[part])
            elif part:
                # BPE encode this text segment
                pre_tokens = self._pre_tokenize(part)
                for word in pre_tokens:
                    byte_tokens = self._text_to_byte_tokens(word)
                    merged = self._apply_merges(byte_tokens)
                    for token in merged:
                        if token in self.vocab:
                            token_ids.append(self.vocab[token])
                        else:
                            token_ids.append(self.special_tokens["[UNK]"])

        return token_ids

    def _apply_merges(self, tokens: List[str]) -> List[str]:
        """Apply learned BPE merges to a sequence of tokens."""
        if len(tokens) <= 1:
            return tokens

        while True:
            # Find the highest-priority merge that can be applied
            best_pair = None
            best_rank = float("inf")

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            tokens = self._merge_pair(tokens, best_pair)

        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        if not self._initialized:
            raise RuntimeError("Tokenizer not trained. Call train() first.")

        byte_values = []
        text_parts = []

        for tid in token_ids:
            if tid in self.special_tokens_reverse:
                # Flush accumulated bytes
                if byte_values:
                    text_parts.append(bytes(byte_values).decode("utf-8", errors="replace"))
                    byte_values = []
                text_parts.append(self.special_tokens_reverse[tid])
            elif tid in self.inverse_vocab:
                token_str = self.inverse_vocab[tid]
                # Convert token string back to bytes
                for char_or_hex in self._token_to_bytes(token_str):
                    byte_values.append(char_or_hex)
            # else: unknown ID, skip

        # Flush remaining bytes
        if byte_values:
            text_parts.append(bytes(byte_values).decode("utf-8", errors="replace"))

        return "".join(text_parts)

    def _token_to_bytes(self, token: str) -> List[int]:
        """Convert a merged token string back to a list of byte values."""
        byte_values = []
        i = 0
        while i < len(token):
            if token[i:].startswith("<0x") and ">" in token[i:]:
                end = token.index(">", i) + 1
                hex_str = token[i + 3 : end - 1]
                byte_values.append(int(hex_str, 16))
                i = end
            else:
                byte_values.extend(token[i].encode("utf-8"))
                i += 1
        return byte_values

    def extend_vocabulary(self, new_corpus: List[str], n_new_tokens: int = 256):
        """
        Extend vocabulary with new BPE merges from new data.
        Uses reserved token slots.
        """
        if not self._initialized:
            raise RuntimeError("Tokenizer not trained. Call train() first.")

        current_size = len(self.vocab)
        max_size = self.config.vocab_size

        n_available = max_size - current_size
        n_to_add = min(n_new_tokens, n_available)

        if n_to_add <= 0:
            logger.warning("No reserved token slots available for extension")
            return

        logger.info(f"Extending vocabulary by up to {n_to_add} tokens")

        # Tokenize new corpus using current vocabulary
        word_freqs: Dict[tuple, int] = defaultdict(int)
        for text in new_corpus:
            pre_tokens = self._pre_tokenize(text)
            for word in pre_tokens:
                byte_tokens = self._text_to_byte_tokens(word)
                merged = self._apply_merges(byte_tokens)
                word_freqs[tuple(merged)] += 1

        # Find new merges
        for _ in range(n_to_add):
            pair_counts = Counter()
            for word_tokens, freq in word_freqs.items():
                for i in range(len(word_tokens) - 1):
                    pair = (word_tokens[i], word_tokens[i + 1])
                    pair_counts[pair] += freq

            if not pair_counts:
                break

            best_pair, count = pair_counts.most_common(1)[0]
            if count < self.config.min_bpe_frequency:
                break

            merged_token = best_pair[0] + best_pair[1]
            new_id = len(self.vocab)
            self.vocab[merged_token] = new_id
            self.inverse_vocab[new_id] = merged_token
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merge_ranks)

            # Apply merge
            new_word_freqs = {}
            for word_tokens, freq in word_freqs.items():
                new_tokens = tuple(
                    self._merge_pair(list(word_tokens), best_pair)
                )
                new_word_freqs[new_tokens] = (
                    new_word_freqs.get(new_tokens, 0) + freq
                )
            word_freqs = new_word_freqs

        logger.info(f"Vocabulary extended to {len(self.vocab)} tokens")

    def unk_rate(self, texts: List[str]) -> float:
        """Calculate the UNK token rate for given texts."""
        total = 0
        unk_count = 0
        unk_id = self.special_tokens["[UNK]"]
        for text in texts:
            ids = self.encode(text)
            total += len(ids)
            unk_count += sum(1 for i in ids if i == unk_id)
        return unk_count / max(total, 1)

    def save(self, path: Optional[Path] = None):
        """Save tokenizer state to JSON."""
        if path is None:
            path = self.config.tokenizer_path

        state = {
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
            "special_tokens": self.special_tokens,
            "vocab_size": len(self.vocab),
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
        logger.info(f"Tokenizer saved to {path}")

    def load(self, path: Optional[Path] = None):
        """Load tokenizer state from JSON."""
        if path is None:
            path = self.config.tokenizer_path

        if not path.exists():
            raise FileNotFoundError(f"No tokenizer at {path}")

        with open(path, "r") as f:
            state = json.load(f)

        self.vocab = state["vocab"]
        self.inverse_vocab = {int(v): k for k, v in self.vocab.items()}
        self.merges = [tuple(m) for m in state["merges"]]
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.special_tokens = state.get("special_tokens", SPECIAL_TOKENS)
        self.special_tokens_reverse = {v: k for k, v in self.special_tokens.items()}
        self._initialized = True
        logger.info(
            f"Tokenizer loaded from {path}: {len(self.vocab)} tokens"
        )

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens["[PAD]"]

    @property
    def unk_token_id(self) -> int:
        return self.special_tokens["[UNK]"]

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens["[BOS]"]

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens["[EOS]"]

    @property
    def current_vocab_size(self) -> int:
        return len(self.vocab)
