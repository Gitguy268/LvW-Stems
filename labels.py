"""Generate Spleeter soft targets for eligible, credited FMA excerpts only."""
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import numpy as np
import onnxruntime as ort

CACHE = Path("data/spleeter-fma")
STEMS = ("vocals", "drums", "bass", "other")
N = 515 * 1024


def allowed(url):
    return bool(re.fullmatch(
        r"https?://creativecommons\.org/(?:licenses/by/(?:[1-4]\.0|2\.5)(?:/[a-z]{2})?|publicdomain/zero/1\.0)/?", url))


def targets(models, pcm):
    frames = np.lib.stride_tricks.sliding_window_view(pcm.T, 4096, axis=1)[:, ::1024]
    spec = np.fft.rfft(frames * np.hanning(4097)[:-1].astype("f"), axis=-1)[..., :1024]
    mag = np.abs(spec)
    estimates = np.stack([m.run(["y"], {"x": mag[:, None]})[0][:, 0] for m in models], -1)
    power = estimates ** 2 + 2.5e-11
    masks = power / power.sum(-1, keepdims=True)
    # A shared stereo mask minimizes squared error when weighted by channel energy.
    weight = mag[..., None] ** 2 + 1e-10
    masks = (weight * masks).sum(0) / weight.sum(0)
    if not np.allclose(masks.sum(-1), 1, atol=1e-5):
        raise ValueError("Invalid teacher masks")
    return np.concatenate([mag.transpose(1, 2, 0), masks], axis=-1).astype("float16")


def main(metadata, audio, limit):
    CACHE.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    models = [ort.InferenceSession(f"data/spleeter/{s}.onnx", opts, providers=["CPUExecutionProvider"]) for s in STEMS]
    with open(metadata, newline="") as f:
        rows = [r for r in csv.DictReader(f) if allowed(r["license_url"]) and r["track_id"].isdecimal()]
    random.Random(42).shuffle(rows)
    credits = []
    seen = set()
    for row in rows:
        key = row["track_id"]
        path = Path(audio) / f"{key}.mp3"
        output = CACHE / f"{key}.npy"
        if len(credits) >= int(limit):
            break
        if not path.is_file():
            continue
        try:
            minutes, seconds = map(int, row["track_duration"].split(":"))
            start = max(0, (minutes * 60 + seconds - N / 44100) / 2)
        except ValueError:
            continue
        credit = {k: row[k] for k in ("track_id", "track_title", "artist_name", "track_url", "license_url", "track_file")}
        credit.update(start=start, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if credit["sha256"] in seen:
            continue
        if not output.exists() or not output.with_suffix(".json").exists() or json.loads(output.with_suffix(".json").read_text()) != credit:
            proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i",
                str(path), "-t", "12", "-ar", "44100", "-ac", "2", "-f", "f32le", "-"], stdout=subprocess.PIPE)
            if proc.returncode or len(proc.stdout) < N * 8:
                continue
            x = np.frombuffer(proc.stdout, "<f4", count=N * 2).reshape(-1, 2)
            if not np.isfinite(x).all() or x.std() < .001:
                continue
            with output.with_suffix(".tmp").open("wb") as f:
                np.save(f, targets(models, x))
            output.with_suffix(".tmp").replace(output)
            output.with_suffix(".json").write_text(json.dumps(credit))
        seen.add(credit["sha256"])
        credits.append(credit)
        print(len(credits), key, flush=True)
    if len(credits) != int(limit):
        raise ValueError("Insufficient eligible FMA tracks")
    Path("credits.json").write_text(json.dumps(credits, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
