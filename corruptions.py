import torch

CONDITIONS = (
    "complete",
    "missing_acc",
    "missing_gyro",
    "partial_acc",
    "partial_gyro",
    "noise_acc_0.5",
    "noise_acc_1.0",
    "noise_acc_2.0",
    "noise_gyro_0.5",
    "noise_gyro_1.0",
    "noise_gyro_2.0",
)


def gap_mask(count, gen, device):
    starts = torch.randint(65, (count, 1), generator=gen, device=device)
    time = torch.arange(128, device=device)
    return ((time >= starts) & (time < starts + 64)).unsqueeze(1)


def corrupt(x, condition, seed=0):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    x = x.clone()
    mask = x.new_ones(len(x), 2)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    if condition != "complete":
        fields = condition.split("_")
        m = int(fields[1] == "gyro")
        if fields[0] == "missing":
            x[:, m] = 0
            mask[:, m] = 0
        elif fields[0] == "partial":
            x[:, m].masked_fill_(gap_mask(len(x), gen, x.device), 0)
        else:
            x[:, m] += float(fields[2]) * torch.randn(
                x[:, m].shape, generator=gen, device=x.device
            )
    return x, mask


def train_corrupt(x, gen=None):
    x = x.clone()
    mask = x.new_ones(len(x), 2)
    kind = torch.randint(7, (len(x),), generator=gen, device=x.device)
    for m in range(2):
        missing = kind == 1 + m
        mask[missing, m] = 0
        x[missing, m] = 0
        noisy = kind == 3 + m
        sub = x[noisy, m]
        sigma = torch.rand(len(sub), 1, 1, generator=gen, device=x.device) * 2
        x[noisy, m] += sigma * torch.randn(sub.shape, generator=gen, device=x.device)
        partial = kind == 5 + m
        sub = x[partial, m]
        x[partial, m] = sub.masked_fill(gap_mask(len(sub), gen, x.device), 0)
    return x, mask
