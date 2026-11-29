"""Load the official UCI HAR windows, including the official nested ZIP."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
LABELS = ("walk", "upstairs", "downstairs", "sit", "stand", "lie")


def dataset(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".download")
        urllib.request.urlretrieve(URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Official archive checksum changed.")
        tmp.replace(path)

    def part(read, split):
        def signal(prefix):
            return np.stack(
                [
                    read(f"{split}/Inertial Signals/{prefix}_{axis}_{split}.txt")
                    for axis in "xyz"
                ],
                axis=1,
            )

        x = np.stack([signal("total_acc"), signal("body_gyro")], axis=1)
        y = read(f"{split}/y_{split}.txt").astype("int64") - 1
        ids = read(f"{split}/subject_{split}.txt").astype("int64")
        assert x.shape == (len(y), 2, 3, 128) and len(y) == len(ids)
        assert np.isfinite(x).all() and set(y) == set(range(6))
        return x, y, ids

    if path.is_dir():
        roots = list(path.rglob("activity_labels.txt"))
        if len(roots) != 1:
            raise ValueError("Expected one extracted UCI HAR Dataset directory.")

        def read(rel):
            return np.loadtxt(roots[0].parent / rel, dtype=np.float32)

        return part(read, "train"), part(read, "test")

    raw = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        if "UCI HAR Dataset.zip" in outer.namelist():
            if hashlib.sha256(raw).hexdigest() != SHA256:
                raise ValueError("Unexpected outer archive checksum.")
            raw = outer.read("UCI HAR Dataset.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as inner:

        def read(rel):
            with inner.open("UCI HAR Dataset/" + rel) as f:
                return np.loadtxt(f, dtype=np.float32)

        return part(read, "train"), part(read, "test")


def split_windows(x, y, ids, test_ids):
    tr, va = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, y, ids)
    )
    assert set(ids[tr]).isdisjoint(ids[va])
    assert set(ids).isdisjoint(test_ids)
    assert len(set(ids)) == 21 and len(set(test_ids)) == 9
    return tr, va


def synthetic():
    rng = np.random.default_rng(12)
    subjects = np.repeat(np.arange(1, 31), 12)
    y = np.tile(np.arange(6), 60)
    x = rng.normal(size=(len(y), 2, 3, 128)).astype("float32")
    x[:, :, 0] += y[:, None, None] * 0.3
    dev = subjects <= 21
    return (x[dev], y[dev], subjects[dev]), (x[~dev], y[~dev], subjects[~dev])
