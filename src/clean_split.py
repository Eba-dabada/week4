import argparse
import json
import pathlib
import sys
from collections import Counter
from typing import Callable
from src.vocab import tokenize


def dedupe_split(
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
    key_fn: Callable[[dict], tuple[str, ...]],
    max_allowed_train_loss: int = 10,
) -> tuple[dict[str, list[dict]], dict]:
    train_tokens = [tokenize(r["text"]) for r in train_rows]
    val_tokens = [tokenize(r["text"]) for r in val_rows]
    test_tokens = [tokenize(r["text"]) for r in test_rows]
    test_keys = {key_fn(r) for r in test_rows}
    raw_train_keys = {key_fn(r) for r in train_rows}

    train_before_counts = Counter(r["intent"] for r in train_rows)
    clean_train = [r for r in train_rows if key_fn(r) not in test_keys]
    removed_train = len(train_rows) - len(clean_train)

    train_keys = {key_fn(r) for r in clean_train}
    blocked_for_val = test_keys | train_keys
    clean_val = [r for r in val_rows if key_fn(r) not in blocked_for_val]
    removed_val = len(val_rows) - len(clean_val)

    clean_test = list(test_rows)

    train_bow = {tuple(sorted(t)) for t in train_tokens}
    val_bow = {tuple(sorted(t)) for t in val_tokens}
    test_bow = {tuple(sorted(t)) for t in test_tokens}

    train_after_counts = Counter(r["intent"] for r in clean_train)
    train_losses = {
        intent: train_before_counts[intent] - train_after_counts[intent]
        for intent in train_before_counts
        if train_before_counts[intent] != train_after_counts[intent]
    }
    max_train_loss = max(train_losses.values(), default=0)
    if max_train_loss > max_allowed_train_loss:
        raise ValueError(
            f"Intent train loss exceeded {max_allowed_train_loss}: {train_losses}"
        )
    labels_by_keys: dict[tuple[str, ...], set[str]] = {}
    for rows in (train_rows, val_rows, test_rows):
        for r in rows:
            k = key_fn(r)
            
            labels_by_keys.setdefault(k, set()).add(r["intent"])

    label_conflicts = [
        {"token": list(k), "intents": sorted(intents)}
        for k, intents in sorted(labels_by_keys.items())
        if len(intents) > 1
    ]

    log = {
        "pair_matches_pre_removal": {
            "train_in_test": sum(1 for r in train_rows if key_fn(r) in test_keys),
            "val_in_test": sum(1 for r in val_rows if key_fn(r) in test_keys),
            "val_in_train_raw": sum(1 for r in val_rows if key_fn(r) in raw_train_keys),
        },
        "label_conflict_count": len(label_conflicts),
        "label_conflicts": label_conflicts,
        "rows_removed": {"train": removed_train, "val": removed_val, "test": 0},
        "final_counts": {
            "train": len(clean_train),
            "val": len(clean_val),
            "test": len(clean_test),
        },
        "near_duplicate":{
            "train_in_test": len(train_bow & test_bow),
            "val_in_test": len(val_bow & test_bow),
            "train_in_val": len(train_bow & val_bow)
        },
        "train_intent_losses": train_losses,
        "max_train_intent_loss": max_train_loss,
        "train_intents_after": dict(sorted(train_after_counts.items())),
    }
    return {"train": clean_train, "val": clean_val, "test": clean_test}, log

def load_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/splits"),
        help="Input directory containing raw train/val/test JSONL files",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Output directory for clean train/val/test files",
    )
    parser.add_argument(
        "--log-out",
        type=pathlib.Path,
        default=None,
        help="Optional path for dedupe log JSON (defaults to <out>/dedupe_log.json)",
    )
    args = parser.parse_args(argv)

    splits_dir = args.splits_dir
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(splits_dir / "train.jsonl")
    val_rows = load_jsonl(splits_dir / "val.jsonl")
    test_rows = load_jsonl(splits_dir / "test.jsonl")

    cleaned, log = dedupe_split(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        key_fn=lambda r: tuple(tokenize(r["text"])),
    )

    for name, rows in cleaned.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)

    log_path = args.log_out or (out_dir / "dedupe_log.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

    print(json.dumps({
        "rows_removed": log["rows_removed"],
        "final_counts": log["final_counts"],
        "max_train_intent_loss": log["max_train_intent_loss"],
    }, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())