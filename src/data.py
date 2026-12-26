"""Dataset loading, stratified splitting, tokenization, and dynamic padding batches."""

from __future__ import annotations

import random
from typing import List, Sequence, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

Sample = Tuple[List[int], int]


def split_train(rows, shots_per_class: int | None = None, seed: int = 0) -> Tuple[List[int], List[int]]:
    """
    Hold out 10% (at least 1 sample) per class for validation.
    If shots_per_class is set, keep only that many training examples per class.
    """
    by_class: dict[int, List[int]] = {}
    for i, r in enumerate(rows):
        by_class.setdefault(r["label"], []).append(i)
    rng = random.Random(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for ids in by_class.values():
        rng.shuffle(ids)
        n_val = max(1, len(ids) // 10)
        val_idx.extend(ids[:n_val])
        train_idx.extend(ids[n_val:][:shots_per_class])
    return train_idx, val_idx


def load_banking77(
    dataset_name: str,
    model_name: str,
    max_length: int = 128,
    shots_per_class: int | None = None,
) -> Tuple[List[Sample], List[Sample], List[Sample], List[str], AutoTokenizer]:
    """Load and tokenize Banking77 into (TRAIN, VAL, TEST, LABELS, tokenizer)."""
    raw = load_dataset(dataset_name)
    names = {r["label"]: r["label_text"] for r in raw["train"]}
    labels = [names[i] for i in range(len(names))]

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def encode(ds) -> List[Sample]:
        ids = tok(list(ds["text"]), truncation=True, max_length=max_length)["input_ids"]
        return list(zip(ids, ds["label"]))

    tr_idx, va_idx = split_train(raw["train"], shots_per_class)
    train = encode(raw["train"].select(tr_idx))
    val = encode(raw["train"].select(va_idx))
    test = encode(raw["test"])
    return train, val, test, labels, tok


def batches(data: Sequence[Sample], order: Sequence[int], size: int, pad_token_id: int, device: str = "cuda"):
    """Yield dynamically right-padded mini-batches of (input_ids, attention_mask, labels)."""
    for s in range(0, len(order), size):
        rows = [data[i] for i in order[s : s + size]]
        width = max(len(ids) for ids, _ in rows)
        x = torch.full((len(rows), width), pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(x)
        for j, (ids, _) in enumerate(rows):
            x[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[j, : len(ids)] = 1
        y = torch.tensor([label for _, label in rows], dtype=torch.long)
        yield x.to(device), mask.to(device), y.to(device)
