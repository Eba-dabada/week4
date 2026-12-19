from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

DATA_DIR = Path("data")
DATASET_DIR = DATA_DIR / "data"
URL = "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"

def fetch_data() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_file = DATA_DIR / "data_full.json"
    if dataset_file.exists() and file_path.stat().st_size > 0:
        return dataset_file
    tmp_path = dataset_file.with_suffix(".json.tmp")
    try:
        print(f"Downloading {dataset_file.name}...")
        urllib.request.urlretrieve(URL, tmp_path)
        tmp_path.replace(dataset_file)
    except:
        tmp_path.unlink(missing_ok=True)
        raise
    return dataset_file

def load_data(dataset_dir: Path) ->pd.DataFrame:
    df = pd.read.json(path)
    return df
