import argparse
import json
import pathlib
import sys
import numpy as np
from sklearn.metrics import classification_report
from src.clean_split import load_jsonl
from src.model.train import get_metrics

def trivial(y_train, shape):
    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.size == 0:
        raise ValueError("y_train must not be empty")
    fill_value = int(np.bincount(y_arr).argmax())
    return np.full(shape, fill_value, dtype=np.int64)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--metrics-out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    train_rows = load_jsonl(args.data_dir/"train.jsonl")
    val_rows = load_jsonl(args.data_dir/"val.jsonl")
    class_names = sorted({r["intent"] for r in train_rows})
    label_to_id = {name: i for i, name in enumerate(class_names)}
    
    val_intents = {r["intent"] for r in val_rows}
    missing_intents = sorted(val_intents - set(class_names))
    if missing_intents:
        raise ValueError(f"Validation intents missing from train split: {missing_intents}")

    y_train = np.array([label_to_id[r["intent"]] for  r in train_rows], dtype=np.int64)
    y_val = np.array([label_to_id[r["intent"]] for r in val_rows], dtype=np.int64)

    preds_np = trivial(y_train, y_val.shape)
    raw_metrics = get_metrics(y_val, preds_np)
    per_class_report = classification_report(
        y_val,
        preds_np,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    
    metrics_payload = {"metrics": raw_metrics, "per_class": per_class_report}
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return 0
    
if __name__ == "__main__":
    sys.exit(main())