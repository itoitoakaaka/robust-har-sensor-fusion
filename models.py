import torch
from torch import nn

MODELS = (
    "acc_only",
    "gyro_only",
    "concat_clean",
    "concat_corrupt",
    "gate_clean",
    "gate_corrupt",
    "mean_corrupt",
)


class Encoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv1d(3, 16, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.ReLU(),
        )


class Fusion(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(kind)
        self.kind = kind
        self.single = {"acc_only": 0, "gyro_only": 1}.get(kind)
        self.enc = nn.ModuleList(
            Encoder() for _ in range(1 if self.single is not None else 2)
        )
        self.gate = (
            nn.Sequential(nn.Linear(66, 32), nn.ReLU(), nn.Linear(32, 2))
            if kind.startswith("gate")
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(66 if kind.startswith("concat") else 34, 32),
            nn.ReLU(),
            nn.Linear(32, 6),
        )

    def forward(self, x, mask):
        if self.single is not None:
            visible = mask[:, self.single : self.single + 1]
            h = self.enc[0](x[:, self.single]) * visible
            used = torch.zeros_like(mask)
            used[:, self.single] = visible[:, 0]
            return self.head(torch.cat([h, used], dim=1)), None

        h = torch.stack([encoder(x[:, i]) for i, encoder in enumerate(self.enc)], dim=1)
        h = h * mask.unsqueeze(2)
        joined = torch.cat([h.flatten(1), mask], dim=1)
        if self.kind.startswith("concat"):
            return self.head(joined), None
        if self.gate is None:
            weight = mask / mask.sum(1, keepdim=True)
        else:
            weight = torch.softmax(
                self.gate(joined).masked_fill(mask == 0, -torch.inf), dim=1
            )
        fused = (weight.unsqueeze(2) * h).sum(1)
        return self.head(torch.cat([fused, mask], dim=1)), weight
