"""Shared bits for the run scripts: budgets, seeds, sample files, run records.

Every run writes results/runs/<name>.json with the digest of the training ids
it used, the per-class counts and every prediction, so the summary (and the
sampled-id check) can be redone from these files alone.
"""
import json
import platform
from pathlib import Path

import pandas as pd

from .data import load_split, training_pool
from .metrics import macro_f1
from .sampling import ids_digest, sample_ids

LANGS = ["hi", "ta"]
BUDGETS = [100, 400, 1600, "full"]
SEEDS = [0, 1, 2]
RESULTS = Path("results")
SAMPLE_DIR = RESULTS / "samples"
RUN_DIR = RESULTS / "runs"


def sample_path(lang, budget, seed):
    return SAMPLE_DIR / f"{lang}_b{budget}_s{seed}.txt"


def seeds_for(budget):
    return [0] if budget == "full" else SEEDS


def make_samples():
    """write every (lang, budget, seed) sample once; models only read these"""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    audits = []
    for lang in LANGS:
        pool, audit = training_pool(lang)
        audits.append(audit)
        for budget in BUDGETS:
            n = len(pool) if budget == "full" else budget
            for seed in seeds_for(budget):
                ids = sample_ids(pool, n, seed, lang)
                sample_path(lang, budget, seed).write_text("\n".join(ids) + "\n")
    (RESULTS / "data_audit.json").write_text(json.dumps(audits, indent=2))
    return audits


def read_sample(lang, budget, seed):
    path = sample_path(lang, budget, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing, run `python make_samples.py` first")
    return path.read_text().split()


def train_frame(lang, budget, seed):
    pool, _ = training_pool(lang)
    ids = read_sample(lang, budget, seed)
    df = pool.set_index("id").loc[ids].reset_index()
    return df, ids


def test_frame(lang):
    return load_split(lang, "test")


def record(name, model, mode, train_lang, budget, seed, ids, test, preds, eval_lang, extra=None, label_col="label"):
    score, counts = macro_f1(test[label_col].tolist(), preds)
    rec = {
        "run": name,
        "model": model,
        "mode": mode,
        "train_lang": train_lang,
        "eval_lang": eval_lang,
        "budget": budget,
        "seed": seed,
        "n_train": len(ids),
        "train_ids_digest": ids_digest(ids),
        "n_eval": len(test),
        "macro_f1": score,
        "class_counts": counts,
        "predictions": dict(zip(test["id"], preds)),
        "machine": platform.processor() or platform.machine(),
    }
    if extra:
        rec.update(extra)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / f"{name}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def load_runs():
    rows = [json.loads(p.read_text()) for p in sorted(RUN_DIR.glob("*.json"))]
    return rows


def runs_table():
    keep = ["run", "model", "mode", "train_lang", "eval_lang", "budget", "seed", "n_train", "macro_f1",
            "train_seconds", "predict_seconds"]
    return pd.DataFrame([{k: r.get(k) for k in keep} for r in load_runs()])
