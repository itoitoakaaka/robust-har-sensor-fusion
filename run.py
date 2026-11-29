"""Fit on participant-disjoint training/validation sets and score frozen checkpoints."""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import f1_score
from torch import nn

from corruptions import CONDITIONS, corrupt, train_corrupt
from data import SHA256, dataset, split_windows, synthetic
from models import MODELS, Fusion

VALIDATION = (
    "complete",
    "missing_acc",
    "missing_gyro",
    "partial_acc",
    "partial_gyro",
    "noise_acc_1.0",
    "noise_gyro_1.0",
)
DRAWS = (3001, 3002, 3003)


@torch.inference_mode()
def predict(model, inputs):
    model.eval()
    predictions, weights = [], []
    for batch, mask in zip(inputs[0].split(256), inputs[1].split(256)):
        logits, w = model(batch, mask)
        predictions.append(logits.argmax(1).cpu().numpy().astype(np.uint8))
        if model.gate is not None:
            weights.append(w[:, 0].cpu().numpy().copy())
    return np.concatenate(predictions), np.concatenate(weights) if weights else None


def fit(kind, x, y, val, vy, seed, epochs):
    torch.manual_seed(seed)
    model = Fusion(kind).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    shuffle = torch.Generator().manual_seed(seed + 100)
    aug = torch.Generator(device=x.device).manual_seed(seed + 200)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(y), generator=shuffle).split(128):
            a = x[idx]
            a, mask = (
                train_corrupt(a, aug)
                if kind.endswith("_corrupt")
                else (a, a.new_ones(len(a), 2))
            )
            opt.zero_grad()
            logits, _ = model(a, mask)
            nn.functional.cross_entropy(logits, y[idx]).backward()
            opt.step()
        conds = ("complete",) if kind.endswith("_only") else VALIDATION
        scores = [
            f1_score(
                vy,
                predict(model, val[c])[0],
                labels=range(6),
                average="macro",
                zero_division=0,
            )
            for c in conds
        ]
        score = float(np.mean(scores))
        history.append(score)
        if score > best + 1e-6:
            best, best_epoch = score, epoch
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(state)
    return model, best_epoch, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/uci_har.zip"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument(
        "--smoke", action="store_true", help="Synthetic end-to-end check only"
    )
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("Specify positive epochs and distinct seeds.")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    out = args.out
    if (out / "protocol.json").exists():
        p.error("Choose a new output directory to preserve the existing experiment.")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)
    (x, y, ids), (test, ty, ts) = synthetic() if args.smoke else dataset(args.data)
    tr, va = split_windows(x, y, ids, ts)
    assert set(y[tr]) == set(y[va]) == set(ty) == set(range(6))
    mean = x[tr].mean(axis=(0, 3), keepdims=True, dtype=np.float64).astype("float32")
    sd = (
        x[tr]
        .std(axis=(0, 3), keepdims=True, dtype=np.float64)
        .astype("float32")
        .clip(1e-6)
    )

    def norm(a):
        return torch.from_numpy((a - mean) / sd).to(args.device)

    tx, vx, test = norm(x[tr]), norm(x[va]), norm(test)
    val = {c: corrupt(vx, c, 2001) for c in VALIDATION}
    splits = {
        k: {"ids": sorted(np.unique(g).tolist()), "n_windows": len(g)}
        for k, g in [("train", ids[tr]), ("validation", ids[va]), ("test", ts)]
    }
    meta = {
        "dataset": "SYNTHETIC SMOKE ONLY" if args.smoke else "UCI HAR",
        "official_outer_sha256": None if args.smoke else SHA256,
        "device": args.device,
        "split_seed": 42,
        "splits": splits,
        "mean": mean.ravel().tolist(),
        "sd": sd.ravel().tolist(),
        "epochs": args.epochs,
        "seeds": args.seeds,
        "test_draws": DRAWS,
        "models": MODELS,
        "conditions": CONDITIONS,
        "normalization_shape": [1, 2, 3, 1],
        "validation": VALIDATION,
        "threads": args.threads,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(out / "test_index.npz", y=ty, subject=ts)
    target = torch.from_numpy(y[tr]).to(args.device)
    for seed in args.seeds:
        for kind in MODELS:
            model, epoch, history = fit(kind, tx, target, val, y[va], seed, args.epochs)
            key = f"{kind}_{seed}"
            torch.save(model.state_dict(), out / "checkpoints" / (key + ".pt"))
            (out / "checkpoints" / (key + ".json")).write_text(
                json.dumps(
                    {
                        "best_epoch": epoch,
                        "validation_macro_f1": history,
                        "parameters": sum(p.numel() for p in model.parameters()),
                    },
                    indent=2,
                )
            )
            values = {}
            for c in CONDITIONS:
                draws = DRAWS if c.startswith(("partial", "noise")) else DRAWS[:1]
                for d in draws:
                    pred, w = predict(model, corrupt(test, c, d))
                    values[f"{c}_{d}_pred"] = pred
                    if w is not None:
                        values[f"{c}_{d}_wacc"] = w
            np.savez_compressed(out / "predictions" / (key + ".npz"), **values)
            print(f"Finished {key}, selected epoch {epoch}/{len(history)}", flush=True)


if __name__ == "__main__":
    main()
