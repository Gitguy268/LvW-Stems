"""Learn shared-stereo masks from Spleeter. Reserve the final 32 FMA clips for selection."""
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from labels import CACHE, allowed
from model import Stems, features


def load_data():
    rows = json.loads(Path("credits.json").read_text())
    if len(rows) < 64 or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Need distinct tracks and a validation set")
    # Keep compressed magnitudes and soft masks in memory on a 16 GB machine.
    data = np.empty((len(rows), 512, 1024, 6), dtype=np.uint8)
    for i, row in enumerate(rows):
        key = row["track_id"]
        if not key.isdecimal() or not allowed(row["license_url"]) or json.loads((CACHE / f"{key}.json").read_text()) != row:
            raise ValueError("Invalid provenance")
        a = np.load(CACHE / f"{key}.npy").astype("f")
        if not np.isfinite(a).all() or not np.allclose(a[..., 2:].sum(-1), 1, atol=.002):
            raise ValueError(key)
        data[i, ..., :2] = np.round(np.log1p(a[..., :2]) * 32).clip(0, 255)
        data[i, ..., 2:] = np.round(a[..., 2:] * 255).clip(0, 255)
    return torch.from_numpy(data)


def loss(net, batch, augment):
    x = batch.float()
    mag = torch.expm1(x[..., :2] / 32)
    if augment:
        mag = mag * torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(.5, 1.5)
    target = x[..., 2:] / 255
    pred = net(features(mag))
    weights = mag.mean(-1).sqrt()
    ce = -(target * pred.clamp_min(1e-7).log()).sum(-1)
    return (ce * weights).sum() / weights.sum().clamp_min(1e-6)


def train(steps):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    rng = np.random.default_rng(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    data = load_data()
    n = len(data) - 32
    net = Stems().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0004)
    start = time.monotonic()
    best = math.inf
    print(device, n, steps, flush=True)
    for i in range(1, steps + 1):
        ids = rng.integers(n, size=8)
        starts = rng.integers(449, size=8)
        batch = torch.stack([data[j, t:t+64] for j, t in zip(ids, starts)]).to(device)
        opt.param_groups[0]["lr"] = .0004 * min(i / 150, 1) * (.55 + .45 * math.cos(math.pi * i / steps))
        opt.zero_grad(set_to_none=True)
        objective = loss(net, batch, True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if i in (1, 10) or i % 100 == 0:
            print(i, objective.item(), round(time.monotonic() - start, 1), flush=True)
        if i % 500 == 0 or i == steps:
            with torch.no_grad():
                val = torch.stack([loss(net, data[j:j+4, 192:320].to(device), False)
                                   for j in range(n, len(data), 4)]).mean().item()
            print("validation", i, val, flush=True)
            if not math.isfinite(val):
                raise ValueError("Nonfinite validation loss")
            if val < best:
                best = val
                torch.save(net.state_dict(), "data/student.tmp")
                Path("data/student.tmp").replace("data/student.pt")
                Path("selection.json").write_text(json.dumps(dict(step=i, loss=val, train=n, validation=32)) + "\n")


if __name__ == "__main__":
    train(int(sys.argv[1]))
