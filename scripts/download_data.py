# downloads the indicglue parquet files we need from the HF hub
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "ai4bharat/indic_glue"
FILES = [
    "bbca.hi/train-00000-of-00001.parquet",
    "bbca.hi/test-00000-of-00001.parquet",
    "inltkh.ta/train-00000-of-00001.parquet",
    "inltkh.ta/validation-00000-of-00001.parquet",
    "inltkh.ta/test-00000-of-00001.parquet",
]

out = Path("data/indic_glue")
for f in FILES:
    p = hf_hub_download(REPO, f, repo_type="dataset")
    (out / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, out / f)
    print(f)
