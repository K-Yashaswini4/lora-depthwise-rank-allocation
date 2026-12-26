"""Aggregate multi-seed results, compute paired bootstrap 95% CIs, and render figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import Sample


def analyze_and_plot(
    out_dir: Path,
    methods: List[str],
    seeds: List[int],
    test_data: List[Sample],
    labels: List[str],
    n_boot: int = 5000,
    boot_seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute summary.csv, differences.csv, per_intent.csv, results.png, and per_intent.png."""
    res = [json.loads((out_dir / f"{m}_seed{s}" / "result.json").read_text(encoding="utf-8")) for m in methods for s in seeds]
    df = pd.DataFrame(res)

    summary = df.groupby("method")[["test_acc", "test_macro_f1", "trainable_params", "train_minutes"]].mean().loc[methods]
    summary["acc_std_over_seeds"] = df.groupby("method")["test_acc"].std()
    summary.to_csv(out_dir / "summary.csv")

    gold = np.array([y for _, y in test_data])
    # Fraction of seeds that correctly classified each test utterance
    correct = {
        m: np.mean([np.array(r["preds"]) == gold for r in res if r["method"] == m], axis=0)
        for m in methods
    }
    boot = np.random.default_rng(boot_seed).integers(0, len(gold), (n_boot, len(gold)))

    def compare(a: str, b: str) -> dict:
        d = correct[a] - correct[b]
        lo, hi = np.percentile(d[boot].mean(axis=1), [2.5, 97.5]) * 100
        return {
            "comparison": f"{a} - {b}",
            "diff_points": float(d.mean() * 100),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "clear_on_this_test_set": bool(lo > 0 or hi < 0),
        }

    pairs = [(m, "base") for m in methods[1:]] + [
        ("increasing", "uniform"),
        ("decreasing", "uniform"),
        ("increasing", "decreasing"),
    ]
    diffs = pd.DataFrame([compare(a, b) for a, b in pairs])
    diffs.to_csv(out_dir / "differences.csv", index=False)

    # 2x2 Summary Figure
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    for m in methods[1:]:
        sample_ranks = res[methods.index(m) * len(seeds)]["ranks"]
        ax[0, 0].step(range(len(sample_ranks)), sample_ranks, label=m, where="mid")
    ax[0, 0].set(title="Rank per layer", xlabel="layer", ylabel="rank")
    ax[0, 0].legend()

    ax[0, 1].bar(
        methods,
        summary["test_acc"] * 100,
        yerr=summary["acc_std_over_seeds"].fillna(0) * 100,
        capsize=4,
    )
    ax[0, 1].set(title="Test accuracy (%), all methods", ylim=(0, 100))

    for m in methods:
        curves = [pd.DataFrame(r["history"]).set_index("step")["val_acc"] for r in res if r["method"] == m]
        mean_curve = pd.concat(curves, axis=1).mean(axis=1) * 100
        ax[1, 0].plot(mean_curve.index, mean_curve.values, marker="o", label=m)
    ax[1, 0].set(title="Validation accuracy during training (%)", xlabel="step")
    ax[1, 0].legend()

    d = diffs.iloc[3:]
    ax[1, 1].errorbar(
        d["diff_points"],
        d["comparison"],
        fmt="o",
        capsize=4,
        xerr=[d["diff_points"] - d["ci_low"], d["ci_high"] - d["diff_points"]],
    )
    ax[1, 1].axvline(0, color="grey", ls="--")
    ax[1, 1].set(title="Schedule differences (points, 95% CI)")

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(plots_dir / "results.png", dpi=150)
    plt.close(fig)

    # Per-intent breakdown (top 10 highest spread across LoRA schedules)
    per = pd.DataFrame(
        {m: [correct[m][gold == c].mean() * 100 for c in range(len(labels))] for m in methods},
        index=labels,
    )
    per["spread"] = per[methods[1:]].max(axis=1) - per[methods[1:]].min(axis=1)
    per.to_csv(out_dir / "per_intent.csv")
    top = per.sort_values("spread", ascending=False).head(10)

    fig2, ax2 = plt.subplots(figsize=(10.5, 7))
    top[methods[1:]].plot.barh(ax=ax2, title="10 intents where schedules differ most (accuracy %)")
    ax2.set_xlabel("Accuracy (%)")
    ax2.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(plots_dir / "per_intent.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return summary, diffs, top
