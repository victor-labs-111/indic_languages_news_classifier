"""Collect results/runs/*.json into tables.

    python summarize.py
"""
import numpy as np
import pandas as pd

from indicclf.data import load_split, training_pool
from indicclf.runs import LANGS, RESULTS, runs_table

BUDGET_ORDER = {"100": 0, "400": 1, "1600": 2, "full": 3}


def class_support():
    rows = []
    for lang in LANGS:
        pool, _ = training_pool(lang)
        test = load_split(lang, "test")
        tr, te = pool["label"].value_counts(), test["label"].value_counts()
        for label in sorted(set(tr.index) | set(te.index)):
            rows.append({"lang": lang, "label": label, "train_pool": int(tr.get(label, 0)), "test": int(te.get(label, 0))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "class_support.csv", index=False)
    return df


def mono_table(t):
    m = t[t["mode"].isin(["mono", "joint"])].copy()
    m["budget"] = m["budget"].astype(str)
    m["model"] = np.where(m["mode"] == "joint", m["model"] + "-joint", m["model"])
    g = m.groupby(["model", "budget", "eval_lang"])
    out = g["macro_f1"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    secs = g["train_seconds"].mean().reset_index(name="train_seconds_mean")
    out = out.merge(secs, on=["model", "budget", "eval_lang"])
    out["order"] = out["budget"].map(BUDGET_ORDER)
    out = out.sort_values(["model", "order", "eval_lang"]).drop(columns="order")
    out.to_csv(RESULTS / "macro_f1.csv", index=False, float_format="%.4f")
    return out


def language_table(out):
    """mean over languages and worst language, per model and budget"""
    p = out.pivot_table(index=["model", "budget"], columns="eval_lang", values="mean").reset_index()
    p["mean_lang"] = p[LANGS].mean(axis=1)
    p["worst_lang"] = p[LANGS].idxmin(axis=1)
    p["worst"] = p[LANGS].min(axis=1)
    p["order"] = p["budget"].map(BUDGET_ORDER)
    p = p.sort_values(["order", "model"]).drop(columns="order")
    lines = ["| model | budget | hi | ta | mean | worst |", "| --- | --- | ---: | ---: | ---: | --- |"]
    for _, r in p.iterrows():
        cells = [f"{r[l]:.3f}" if pd.notna(r[l]) else "-" for l in LANGS]
        lines.append(f"| {r['model']} | {r['budget']} | {' | '.join(cells)} | {r['mean_lang']:.3f} | {r['worst_lang']} {r['worst']:.3f} |")
    (RESULTS / "language_table.md").write_text("\n".join(lines) + "\n")
    return p


def transfer_table(t):
    tr = t[t["mode"].isin(["transfer", "inlang-common"])]
    out = tr.groupby(["model", "mode"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    out.to_csv(RESULTS / "transfer.csv", index=False, float_format="%.4f")
    return out


def main():
    t = runs_table()
    class_support()
    out = mono_table(t)
    language_table(out)
    print(transfer_table(t).to_string(index=False))
    print((RESULTS / "language_table.md").read_text())


if __name__ == "__main__":
    main()
