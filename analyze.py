"""Recompute all estimates from held-out window predictions; bootstrap participant IDs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import LABELS

MODEL_NAMES = {
    "acc_only": "ACC only",
    "gyro_only": "Gyro only",
    "concat_clean": "Concat · clean",
    "concat_corrupt": "Concat · aug.",
    "gate_clean": "Gate · clean",
    "gate_corrupt": "Gate · aug.",
    "mean_corrupt": "Mean · aug.",
}
TICKS = [
    "Clean",
    "ACC absent",
    "Gyro absent",
    "ACC gap",
    "Gyro gap",
    "ACC σ0.5",
    "ACC σ1",
    "ACC σ2",
    "Gyro σ0.5",
    "Gyro σ1",
    "Gyro σ2",
]
PAIRINGS = [
    ("gate_corrupt", "concat_corrupt"),
    ("gate_corrupt", "mean_corrupt"),
    ("concat_corrupt", "concat_clean"),
    ("gate_corrupt", "gate_clean"),
]
BLUE = "#165b9a"


def scores(c):
    diag = c.diagonal(axis1=-2, axis2=-1)
    den = c.sum(-1) + c.sum(-2)
    f1 = np.divide(2.0 * diag, den, out=np.zeros(den.shape), where=den > 0)
    return diag.sum(-1) / c.sum((-2, -1)), f1.mean(-1)


def summarize(out):
    meta = json.loads((out / "protocol.json").read_text())
    index = np.load(out / "test_index.npz")
    y, ids = index["y"], index["subject"]
    subjects, si = np.unique(ids, return_inverse=True)
    count = len(subjects)
    # Identical resampled subject multiplicities for all conditions and models.
    bootstrap = np.random.default_rng(9051).multinomial(
        count, [1 / count] * count, size=4000
    )
    resampled = {}
    metrics, byclass, bysubject, training = [], [], [], []
    for model in meta["models"]:
        condition_samples = {c: [] for c in meta["conditions"]}
        for seed in meta["seeds"]:
            key = f"{model}_{seed}"
            log = json.loads((out / "checkpoints" / (key + ".json")).read_text())
            training.append(
                {
                    "model": model,
                    "seed": seed,
                    "parameters": log["parameters"],
                    "best_epoch": log["best_epoch"],
                    "ran_epochs": len(log["validation_macro_f1"]),
                    "best_validation": log["validation_macro_f1"][
                        log["best_epoch"] - 1
                    ],
                }
            )
            with np.load(out / "predictions" / (key + ".npz")) as prediction:
                for c in meta["conditions"]:
                    draws = (
                        meta["test_draws"]
                        if c.startswith(("noise", "partial"))
                        else meta["test_draws"][:1]
                    )
                    draws_boot = []
                    for d in draws:
                        base = f"{c}_{d}"
                        pred = prediction[base + "_pred"].astype(int)
                        assert (
                            pred.shape == y.shape and pred.min() >= 0 and pred.max() < 6
                        )
                        flat = (si * 6 + y) * 6 + pred
                        cms = np.bincount(flat, minlength=count * 36).reshape(
                            count, 6, 6
                        )
                        cm = cms.sum(0)
                        acc, f1 = scores(cm)
                        boot_cm = (bootstrap @ cms.reshape(count, 36)).reshape(-1, 6, 6)
                        draws_boot.append(scores(boot_cm)[1])
                        weight = prediction.get(base + "_wacc")
                        if weight is not None:
                            assert ((weight >= 0) & (weight <= 1)).all()
                        a = float(weight.mean()) if weight is not None else np.nan
                        ident = {
                            "model": model,
                            "seed": seed,
                            "condition": c,
                            "draw": d,
                        }
                        metrics.append(
                            dict(
                                **ident,
                                accuracy=acc,
                                macro_f1=f1,
                                weight_acc=a,
                                weight_gyro=1.0 - a,
                            )
                        )
                        for k, label in enumerate(LABELS):
                            byclass.append(
                                dict(
                                    **ident,
                                    activity=label,
                                    support=cm[k].sum(),
                                    recall=cm[k, k] / cm[k].sum(),
                                    weight_acc=(
                                        weight[y == k].mean()
                                        if weight is not None
                                        else np.nan
                                    ),
                                )
                            )
                        s_acc, s_f1 = scores(cms)
                        for j, s in enumerate(subjects):
                            bysubject.append(
                                dict(
                                    **ident,
                                    subject=s,
                                    windows=cms[j].sum(),
                                    accuracy=s_acc[j],
                                    macro_f1=s_f1[j],
                                )
                            )
                    condition_samples[c].append(np.mean(draws_boot, axis=0))
        resampled[model] = {c: np.mean(v, axis=0) for c, v in condition_samples.items()}
    df = pd.DataFrame(metrics)
    clean = df[df.condition == "complete"].set_index(["model", "seed"])
    for m in ("macro_f1", "accuracy"):
        df["drop_" + m + "_pp"] = (
            clean[m].reindex(pd.MultiIndex.from_frame(df[["model", "seed"]])).to_numpy()
            - df[m]
        ) * 100
    df.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(training).to_csv(out / "fits.csv", index=False)
    pd.DataFrame(byclass).to_csv(out / "by_activity.csv", index=False)
    pd.DataFrame(bysubject).to_csv(out / "by_participant.csv", index=False)
    measures = [
        "accuracy",
        "macro_f1",
        "drop_accuracy_pp",
        "drop_macro_f1_pp",
        "weight_acc",
        "weight_gyro",
    ]
    seed_means = df.groupby(["model", "condition", "seed"])[measures].mean()
    summary = seed_means.groupby(["model", "condition"]).mean()
    summary["seed_sd_f1"] = seed_means.macro_f1.groupby(["model", "condition"]).std()
    summary["seed_sd_acc"] = seed_means.accuracy.groupby(["model", "condition"]).std()
    summary.to_csv(out / "summary.csv")
    pairs = []
    for left, right in PAIRINGS:
        estimates, dists = [], []
        for c in meta["conditions"]:
            effect = (
                summary.loc[(left, c), "macro_f1"] - summary.loc[(right, c), "macro_f1"]
            ) * 100
            dist = (resampled[left][c] - resampled[right][c]) * 100
            lo, hi = np.percentile(dist, [2.5, 97.5])
            pairs.append((left, right, c, effect, lo, hi))
            if c != "complete":
                estimates.append(effect)
                dists.append(dist)
        lo, hi = np.percentile(np.mean(dists, axis=0), [2.5, 97.5])
        pairs.append((left, right, "mean_10_corruptions", np.mean(estimates), lo, hi))
    pd.DataFrame(
        pairs, columns=["left", "right", "condition", "delta_f1_pp", "lo95", "hi95"]
    ).to_csv(out / "paired_contrasts.csv", index=False)
    return meta, summary.reset_index()


def matrices(meta, frame, figs):
    names = list(MODEL_NAMES)
    cols = meta["conditions"]
    for field, title, filename in [
        ("macro_f1", "Macro-F1 (%)", "macro_f1"),
        ("accuracy", "Accuracy (%)", "accuracy"),
        ("drop_macro_f1_pp", "Macro-F1 loss from clean (pp)", "loss_macro_f1"),
        ("drop_accuracy_pp", "Accuracy loss from clean (pp)", "loss_accuracy"),
    ]:
        values = (
            frame.pivot(index="model", columns="condition", values=field)
            .loc[names, cols]
            .to_numpy()
        )
        if "drop" not in field:
            values *= 100
        fig, ax = plt.subplots(figsize=(11.7, 3.45))
        ax.set(
            xlim=(-0.5, 10.5),
            ylim=(6.5, -0.5),
            yticks=range(7),
            yticklabels=[MODEL_NAMES[n] for n in names],
        )
        ax.set_xticks(range(11), TICKS, rotation=25, ha="left", rotation_mode="anchor")
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        for i, row in enumerate(values):
            for j, val in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    color=BLUE if names[i] == "gate_corrupt" else "#16191c",
                    weight="bold" if names[i] == "gate_corrupt" else "normal",
                )
            ax.axhline(i + 0.5, color="#d9dce0", lw=0.65)
        for j in (0.5, 2.5, 4.5, 7.5):
            ax.axvline(j, color="#bcbfc5", lw=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.suptitle(title, x=0.015, y=0.99, ha="left", fontsize=14, weight="bold")
        fig.subplots_adjust(left=0.14, right=0.99, bottom=0.04, top=0.69)
        fig.savefig(figs / (filename + ".png"), dpi=180, facecolor="white")
        plt.close(fig)


def diagnostic_plots(out, frame, figs):
    fig, axes = plt.subplots(
        1, 2, figsize=(9.2, 3.3), sharey=True, layout="constrained"
    )
    for ax, mod in zip(axes, ("acc", "gyro")):
        for model, col, line in [
            ("gate_clean", "#4d5155", "--"),
            ("gate_corrupt", BLUE, "-"),
        ]:
            w = frame[frame.model == model].set_index("condition")["weight_" + mod]
            labels = ["complete"] + [f"noise_{mod}_{s}" for s in ("0.5", "1.0", "2.0")]
            ax.plot(
                [0, 0.5, 1.0, 2.0],
                w[labels],
                marker="o",
                ls=line,
                color=col,
                label=MODEL_NAMES[model],
            )
        ax.set(
            ylim=(-0.03, 1.03),
            xticks=[0, 0.5, 1.0, 2.0],
            xlabel="Injected noise SD",
            title=mod.upper() + " noise",
        )
        ax.grid(axis="y", color="#ddd", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Weight of the perturbed stream")
    axes[1].legend(frameon=False, fontsize=9)
    fig.savefig(figs / "gate_weights.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6), sharex=True, layout="constrained")
    for col, mod in enumerate(("acc", "gyro")):
        for model, color, style in [
            ("concat_corrupt", "#202327", "--"),
            ("mean_corrupt", "#696e72", ":"),
            ("gate_corrupt", BLUE, "-"),
        ]:
            part = frame[frame.model == model].set_index("condition")
            conditions = ["complete"] + [
                f"noise_{mod}_{s}" for s in ("0.5", "1.0", "2.0")
            ]
            for i, field in enumerate(("macro_f1", "drop_macro_f1_pp")):
                vals = part.loc[conditions, field] * (100 if i == 0 else 1)
                axes[i, col].plot(
                    [0, 0.5, 1.0, 2.0],
                    vals,
                    color=color,
                    ls=style,
                    marker={"-": "o", "--": "s", ":": "^"}[style],
                    label=MODEL_NAMES[model],
                )
        axes[0, col].set_title(
            "Noise on " + ("accelerometer" if mod == "acc" else "gyroscope")
        )
        axes[1, col].set_xlabel("Injected noise SD")
    for row in axes:
        lo = min(ax.get_ylim()[0] for ax in row)
        hi = max(ax.get_ylim()[1] for ax in row)
        for ax in row:
            ax.set(ylim=(lo, hi), xticks=[0, 0.5, 1.0, 2.0])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#ddd", lw=0.7)
    axes[0, 0].set_ylabel("Macro-F1 (%)")
    axes[1, 0].set_ylabel("Loss from clean (pp)")
    axes[0, 1].legend(frameon=False, fontsize=9)
    fig.savefig(figs / "noise_response.png", dpi=180)
    plt.close(fig)
    contrasts = pd.read_csv(out / "paired_contrasts.csv").query(
        "condition == 'mean_10_corruptions'"
    )
    fig, ax = plt.subplots(figsize=(7.7, 2.7), layout="constrained")
    for i, r in enumerate(contrasts.itertuples()):
        color = BLUE if i <= 1 else "#202327"
        ax.plot([r.lo95, r.hi95], [i, i], color=color, lw=2)
        ax.scatter(r.delta_f1_pp, i, color=color, s=32, zorder=3)
    ax.axvline(0, color="0.6", ls=":", lw=1.2)
    ax.set(
        yticks=range(4),
        yticklabels=[
            "Gate − concat  |  augmented",
            "Gate − mean  |  augmented",
            "Augmented − clean  |  concat",
            "Augmented − clean  |  gate",
        ],
        xlabel="Paired Macro-F1 difference (pp) · mean of 10 corruptions",
        ylim=(3.5, -0.5),
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(figs / "contrasts.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--figs", type=Path, default=Path("figures"))
    a = p.parse_args()
    a.figs.mkdir(parents=True, exist_ok=True)
    protocol, summary = summarize(a.out)
    matrices(protocol, summary, a.figs)
    diagnostic_plots(a.out, summary, a.figs)
