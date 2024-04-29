"""Collect results/runs/*.json into tables + the sample-efficiency plot.

    python summarize.py
"""
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from indicclf.data import load_split, training_pool  # noqa: E402
from indicclf.metrics import f1_from_counts  # noqa: E402
from indicclf.runs import LANGS, RESULTS, load_runs, runs_table  # noqa: E402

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


def plot(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = {"100": 100, "400": 400, "1600": 1600}
    full_n = {lang: training_pool(lang)[0].shape[0] for lang in LANGS}
    for ax, lang in zip(axes, LANGS):
        sub = out[out["eval_lang"] == lang]
        for model, g in sub.groupby("model"):
            x = [xs.get(b, full_n[lang]) for b in g["budget"]]
            order = np.argsort(x)
            ax.errorbar(np.array(x)[order], g["mean"].values[order], yerr=g["std"].fillna(0).values[order],
                        marker="o", capsize=3, label=model)
        ax.set_xscale("log")
        ax.set_title({"hi": "Hindi (bbca.hi, 14 classes)", "ta": "Tamil (inltkh.ta, 3 classes)"}[lang])
        ax.set_xlabel("labelled training examples")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1 (mean ± sd over seeds)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "sample_efficiency.png", dpi=120)


def transfer_table(t):
    tr = t[t["mode"].isin(["transfer", "inlang-common"])]
    out = tr.groupby(["model", "mode"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    out.to_csv(RESULTS / "transfer.csv", index=False, float_format="%.4f")
    return out


def errors(runs, budget=400):
    """per-class F1 + most common confusions for each model at one budget, seed 0"""
    lines = [f"# Errors at budget {budget}, seed 0\n"]
    for lang in LANGS:
        test = load_split(lang, "test").set_index("id")
        for r in runs:
            if r["mode"] != "mono" or r["eval_lang"] != lang or str(r["budget"]) != str(budget) or r["seed"] != 0:
                continue
            lines.append(f"## {r['model']} / {lang}  (macro-F1 {r['macro_f1']:.3f})\n")
            lines.append("| class | support | F1 |\n| --- | ---: | ---: |")
            for label, c in sorted(r["class_counts"].items(), key=lambda kv: -kv[1]["support"]):
                lines.append(f"| {label} | {c['support']} | {f1_from_counts(c):.2f} |")
            conf = Counter((test.loc[i, "label"], p) for i, p in r["predictions"].items() if test.loc[i, "label"] != p)
            lines.append("\nmost common mistakes (true -> predicted):\n")
            for (a, b), n in conf.most_common(5):
                lines.append(f"- {a} -> {b}: {n}")
            lines.append("")
    (RESULTS / "errors.md").write_text("\n".join(lines))


def main():
    t = runs_table()
    runs = load_runs()
    class_support()
    out = mono_table(t)
    language_table(out)
    plot(out)
    print(transfer_table(t).to_string(index=False))
    errors(runs)
    t.drop(columns=["run"]).groupby(["model", "mode", "train_lang", "budget"], dropna=False)[
        ["train_seconds", "predict_seconds"]].mean().round(1).to_csv(RESULTS / "compute.csv")
    print((RESULTS / "language_table.md").read_text())


if __name__ == "__main__":
    main()
