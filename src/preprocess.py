from pathlib import Path
import urllib.request
import json
import pandas as pd
import hashlib

DATA_DIR = Path("data")
URL = "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"
EXPECTED_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_sha256(path: Path, expected: str) -> str:
    actual = sha256_of(path)
    normalized = expected.strip().lower()
    if normalized and actual != normalized:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {normalized}, got {actual}"
        )
    return actual


def fetch_data() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_file = DATA_DIR / "data_full.json"
    if dataset_file.exists() and dataset_file.stat().st_size > 0:
        try:
            assert_sha256(dataset_file, EXPECTED_SHA256)
            return dataset_file
        except ValueError:
            print("Cached data_full.json failed SHA-256; re-downloading...")

    tmp_path = dataset_file.with_suffix(".json.tmp")
    try:
        print(f"Downloading {dataset_file.name}...")
        urllib.request.urlretrieve(URL, tmp_path)
        actual_hash = assert_sha256(tmp_path, EXPECTED_SHA256)
        print(f"File SHA-256: {actual_hash}")
        tmp_path.replace(dataset_file)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dataset_file


def load_data(dataset_file: Path) -> pd.DataFrame:
    assert_sha256(dataset_file, EXPECTED_SHA256)
    raw = json.loads(dataset_file.read_text(encoding="utf-8"))
    rows = [
        {"split": split, "text": text, "intent": intent}
        for split, pairs in raw.items()
        for text, intent in pairs
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = fetch_data()
    df = load_data(path)
    print(df.groupby("split")["intent"].count())