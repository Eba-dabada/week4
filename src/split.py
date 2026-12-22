import argparse
import json
import pathlib
import sys
import pandas as pd
from src.preprocess import fetch_data, load_data, EXPECTED_SHA256, assert_sha256

ALLOWABLE_SPLIT = ("train", "val", "test")

def oos(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    oos_mask = df["split"].str.startswith("oos") | (df["intent"] == "oos")
    dropped_counts = int(oos_mask.sum())

    in_scope = df.loc[~oos_mask & df["split"].isin(ALLOWABLE_SPLIT)].copy()
    split = {
        name: in_scope.loc[in_scope["split"] == name].reset_index(drop=True)
        for name in ALLOWABLE_SPLIT
    }
    counts = {"oos_dropped": dropped_counts, **{k: len(v) for k, v in split.items()}}
    return split, counts

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output directory for train/val/test files")
    parser.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl")
    args = parser.parse_args(argv)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = fetch_data()
    source_sha256 = assert_sha256(dataset_path, EXPECTED_SHA256)
    raw_df = load_data(dataset_path)
    splits, counts = oos(raw_df)

    for name, frame in splits.items():
        target = out_dir / f"{name}.{args.format}"
        if args.format == "jsonl":
            frame.to_json(target, orient="records", lines=True, force_ascii=False)
        else:
            frame.to_parquet(target, index=False)

    manifest = {
        "source_sha256": source_sha256,
        "counts": counts,
        "files": {name: f"{name}.{args.format}" for name in ALLOWABLE_SPLIT},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())