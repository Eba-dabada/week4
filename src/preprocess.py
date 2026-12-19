from pathlib import Path
import urllib.request
import json
import pandas as pd

DATA_DIR = Path("data")
URL = "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"

def fetch_data() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_file = DATA_DIR / "data_full.json"
    if dataset_file.exists() and dataset_file.stat().st_size > 0:
        return dataset_file
    tmp_path = dataset_file.with_suffix(".json.tmp")
    try:
        print(f"Downloading {dataset_file.name}...")
        urllib.request.urlretrieve(URL, tmp_path)
        tmp_path.replace(dataset_file)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise 
    return dataset_file

def load_data(dataset_file: Path) -> pd.DataFrame:
    raw = json.loads(dataset_file.read_text(encoding="utf-8"))
    rows = [{ "split": split, "text": text, "intent": intent}
            for split, pairs in raw.items()
            for text, intent in pairs]
    return pd.DataFrame(rows)

if __name__ == "__main__":
    path = fetch_data()
    df = load_data(path)
    print(df.groupby("split")["intent"].count())