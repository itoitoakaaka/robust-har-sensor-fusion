"""Post hoc intervention: clamp the gate to its own mean on clean training inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from corruptions import corrupt
from data import dataset, split_windows
from models import Fusion
from run import predict


class ConstantLogits(torch.nn.Module):
    def __init__(self, weight_acc):
        super().__init__()
        self.register_buffer("scores", torch.tensor([weight_acc, 1 - weight_acc]).log())

    def forward(self, joined):
        return self.scores.expand(len(joined), -1)


def intervene(data, out):
    meta = json.loads((out / "protocol.json").read_text())
    if meta["dataset"] != "UCI HAR":
        raise ValueError("Expected an official UCI HAR run.")
    (x, y, groups), (test, ty, test_groups) = dataset(data)
    tr, _ = split_windows(x, y, groups, test_groups)

    def norm(arr):
        shape = meta["normalization_shape"]
        mean = np.array(meta["mean"], dtype=np.float32).reshape(shape)
        sd = np.array(meta["sd"], dtype=np.float32).reshape(shape)
        return torch.from_numpy((arr - mean) / sd)

    test = norm(test)
    train = corrupt(norm(x[tr]), "complete")
    rows = []
    for seed in meta["seeds"]:
        key = f"gate_corrupt_{seed}"
        model = Fusion("gate_corrupt")
        model.load_state_dict(
            torch.load(out / "checkpoints" / (key + ".pt"), weights_only=True)
        )
        w = float(predict(model, train)[1].mean())
        model.gate = ConstantLogits(w)
        with np.load(out / "predictions" / (key + ".npz")) as saved:
            for c in meta["conditions"]:
                draws = (
                    meta["test_draws"]
                    if c.startswith(("partial", "noise"))
                    else meta["test_draws"][:1]
                )
                for d in draws:
                    new, _ = predict(model, corrupt(test, c, d))
                    old = saved[f"{c}_{d}_pred"]
                    if c.startswith("missing"):
                        assert np.array_equal(old, new)

                    def f1(pred):
                        return f1_score(
                            ty, pred, average="macro", labels=range(6), zero_division=0
                        )

                    rows.append(
                        {
                            "seed": seed,
                            "condition": c,
                            "draw": d,
                            "train_mean_acc_weight": w,
                            "adaptive_f1": f1(old),
                            "clamped_f1": f1(new),
                            "adaptive_minus_clamped_pp": 100 * (f1(old) - f1(new)),
                            "fraction_changed": (old != new).mean(),
                        }
                    )
    pd.DataFrame(rows).to_csv(out / "gate_intervention.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/uci_har.zip"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    intervene(args.data, args.out)
