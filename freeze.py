"""Recover the original test WAV files from the lossless mirror's validation shards."""
import hashlib
import io
import json
from pathlib import Path
import wave
import pyarrow.parquet as pq

ROOT = Path("data/hq")
LOCK = Path("test-sha256.json")
SOURCES = {"mixture", "vocals", "bass", "drums", "other"}


def freeze():
    rows = {}
    for i in range(22):
        for batch in pq.ParquetFile(f"data/{i}.parquet").iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            root, split, song, file = row["path"].split("/")
            source = row["instrument"]
            if ((root, split) != ("musdb18hq", "test") or song in ("", ".", "..")
                    or source not in SOURCES or file != source + ".wav"):
                raise ValueError(row["path"])
            blob = row["audio"]["bytes"]
            with wave.open(io.BytesIO(blob)) as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (44100, 2, 2):
                    raise ValueError(row["path"])
                frames = wav.getnframes()
            track = rows.setdefault(song, {"frames": frames, "files": {}})
            if frames != track["frames"] or source in track["files"]:
                raise ValueError(row["path"])
            track["files"][source] = hashlib.sha256(blob).hexdigest()
            path = ROOT / song / file
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(blob)
        print(i, len(rows), flush=True)
    if len(rows) != 50 or any(set(t["files"]) != SOURCES for t in rows.values()):
        raise ValueError("Incomplete test set")
    if LOCK.exists() and json.loads(LOCK.read_text()) != rows:
        raise ValueError("Frozen test set changed")
    LOCK.write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")
    print(len(rows), sum(t["frames"] for t in rows.values()) / 44100)


if __name__ == "__main__":
    freeze()
