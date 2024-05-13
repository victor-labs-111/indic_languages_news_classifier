"""Download the IndicGLUE parquet files and mBERT at fixed revisions.

    python scripts/download_data.py

Puts data in data/indic_glue/<config>/ and the model in
models/bert-base-multilingual-cased/. Both folders are git-ignored.
"""
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "ai4bharat/indic_glue"
DATASET_REV = "6dcbebd49d6b12965d433bffcd07e9a786211703"  # "Convert dataset to Parquet (#6)", 2024-01-04
DATA_FILES = {
    "bbca.hi/train-00000-of-00001.parquet": "879f7a778310ded1027c80be11115d0143101bb03e669cb387749a540f77e272",
    "bbca.hi/test-00000-of-00001.parquet": "bfe107242ab37c2b1507d7dfddbf0888f10541e6b26db885ae2357f0ce3c5672",
    "inltkh.ta/train-00000-of-00001.parquet": "c32a7271ea1325ec34ce509fec401a918ec7de9074fec8bb4a9ec816dadb97f6",
    "inltkh.ta/validation-00000-of-00001.parquet": "fbe3310a3b4f4a7e8fc35cc02da99863c075d7c4b18d11350cff5065ffcddbc5",
    "inltkh.ta/test-00000-of-00001.parquet": "1197edb3f56ee3bfff95c58aa078e1683eb4d4300522f45e6a41ba036105eab3",
}

MODEL = "google-bert/bert-base-multilingual-cased"
MODEL_REV = "fdfce55e83dbed325647a63e7e1f5de19f0382ba"  # 2022-11-16
MODEL_FILES = {
    "config.json": None,
    "tokenizer_config.json": None,
    "vocab.txt": None,
    "tokenizer.json": None,
    "model.safetensors": "876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo, rev, files, out_dir, repo_type):
    out_dir = Path(out_dir)
    for name, expected in files.items():
        dest = out_dir / name
        if dest.exists() and (expected is None or sha256(dest) == expected):
            print("ok  ", dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo, name, revision=rev, repo_type=repo_type)
        shutil.copy(cached, dest)
        if expected is not None and sha256(dest) != expected:
            raise RuntimeError(f"checksum mismatch for {dest}")
        print("got ", dest)


if __name__ == "__main__":
    fetch(DATASET, DATASET_REV, DATA_FILES, "data/indic_glue", "dataset")
    fetch(MODEL, MODEL_REV, MODEL_FILES, "models/bert-base-multilingual-cased", "model")
