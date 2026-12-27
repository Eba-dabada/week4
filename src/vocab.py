from collections import Counter
from dataclasses import dataclass
import math
import re

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_PATTERN = r"[a-z0-9']+"
TOKEN_RE = re.compile(TOKEN_PATTERN)


def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("’", "'")
    tokens = TOKEN_RE.findall(normalized)
    return tokens if tokens else [UNK_TOKEN]


def length_stats(lengths: list[int], coverage: float = 0.99) -> dict[str, int]:
    if not lengths:
        raise ValueError("lengths must be non-empty")

    ordered = sorted(lengths)
    n = len(ordered)

    def percentile(q: float) -> int:
        idx = max(0, min(n - 1, math.ceil(q * n) - 1))
        return ordered[idx]

    max_len = next(
        L for L in range(ordered[0], ordered[-1] + 1)
        if sum(x <= L for x in ordered) / n >= coverage
    )
    return {
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
        "max_len": max_len,
    }


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]
    class_names: list[str]
    max_len: int
    pattern: str = TOKEN_PATTERN
    pad_token: str = PAD_TOKEN
    unk_token: str = UNK_TOKEN
    min_freq: int = 3

    @classmethod
    def fit(
        cls,
        train_rows: list[dict],
        val_rows: list[dict],
        test_rows: list[dict],
        coverage: float = 0.99,
        min_freq: int = 3,
    ) -> "Vocab":
        counts = Counter()
        lengths = []
        for row in train_rows:
            toks = tokenize(row["text"])
            lengths.append(len(toks))
            counts.update(toks)

        counts.pop(PAD_TOKEN, None)
        counts.pop(UNK_TOKEN, None)

        filtered = {tok: freq for tok, freq in counts.items() if freq >= min_freq}
        ordered_tokens = sorted(filtered.keys(), key=lambda t: (-filtered[t], t))
        itos = [PAD_TOKEN, UNK_TOKEN, *ordered_tokens]
        stoi = {tok: idx for idx, tok in enumerate(itos)}

        class_names = sorted({row["intent"] for row in train_rows})
        assert len(class_names) == 150, f"Expected 150 classes, got {len(class_names)}"
        assert {row["intent"] for row in val_rows}.issubset(class_names), "val has unseen intents"
        assert {row["intent"] for row in test_rows}.issubset(class_names), "test has unseen intents"

        stats = length_stats(lengths, coverage=coverage)
        return cls(
            stoi=stoi,
            itos=itos,
            class_names=class_names,
            max_len=stats["max_len"],
            min_freq=min_freq,
        )

    def encode(self, text: str) -> list[int]:
        unk_id = self.stoi[self.unk_token]
        return [self.stoi.get(tok, unk_id) for tok in tokenize(text)]

    def to_dict(self) -> dict:
        return {
            "stoi": dict(self.stoi),
            "itos": list(self.itos),
            "class_names": list(self.class_names),
            "max_len": int(self.max_len),
            "pattern": self.pattern,
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "unk_policy": "fallback_to_unk_id",
            "min_freq": int(self.min_freq),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocab":
        return cls(
            stoi={str(k): int(v) for k, v in data["stoi"].items()},
            itos=[str(t) for t in data["itos"]],
            class_names=[str(c) for c in data["class_names"]],
            max_len=int(data["max_len"]),
            pattern=str(data.get("pattern", TOKEN_PATTERN)),
            pad_token=str(data.get("pad_token", PAD_TOKEN)),
            unk_token=str(data.get("unk_token", UNK_TOKEN)),
            min_freq=int(data.get("min_freq") or 3)
        )