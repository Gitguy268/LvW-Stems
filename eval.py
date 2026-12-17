"""Full-song stereo SDR. All 50 songs count equally."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from baseline import Baseline, STEMS, SR
from freeze import ROOT, LOCK


def read(song, name, track):
    path = ROOT / song / (name + ".wav")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != track["files"][name]:
            raise ValueError(path)
    x, rate = sf.read(path, dtype="float32")
    if rate != SR or x.shape != (track["frames"], 2):
        raise ValueError(path)
    return torch.from_numpy(x.T)


def sdr(target, output):
    return float(10 * torch.log10((target.square().sum(dtype=torch.float64) + 1e-7) /
                                 ((target - output).square().sum(dtype=torch.float64) + 1e-7)))


def main(which):
    torch.set_num_threads(4)
    tracks = json.loads(LOCK.read_text())
    if len(tracks) != 50:
        raise ValueError("Need all test songs")
    if which == "baseline":
        separator = Baseline()
        identifier = "htdemucs-d9fa1413"
    elif which == "student":
        from separate import Student
        separator = Student()
        identifier = separator.sha256
    else:
        raise ValueError(which)
    dest = Path(f"data/{which}-{identifier}.json")
    scores = json.loads(dest.read_text()) if dest.exists() else {}
    for n, (song, track) in enumerate(tracks.items(), 1):
        if song in scores:
            continue
        start = time.monotonic()
        out = separator(read(song, "mixture", track))
        if out.shape != (4, 2, track["frames"]) or not torch.isfinite(out).all():
            raise ValueError(song)
        scores[song] = [sdr(read(song, k, track), y) for k, y in zip(STEMS, out)]
        del out
        dest.with_suffix(".tmp").write_text(json.dumps(scores))
        dest.with_suffix(".tmp").replace(dest)
        print(n, round(time.monotonic() - start, 2), scores[song], flush=True)
    mean = np.mean([scores[k] for k in tracks], axis=0)
    report = dict(zip(STEMS, mean), mean=mean.mean(), tracks=len(tracks), model=identifier)
    if which == "student":
        baseline = json.loads(Path("baseline.json").read_text())
        report["passed"] = all(report[s] >= baseline[s] - 2 for s in STEMS)
    print(report)
    Path(which + ".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
