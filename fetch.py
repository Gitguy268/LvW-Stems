"""Pin and verify the external files used for evaluation and pseudo-labels."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def fetch(kind, name, revision, prefix, paths):
    api = f"https://huggingface.co/api/{kind}/{name}/tree/{revision}/{prefix}"
    entries = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "4", api]))
    hashes = {e["path"]: e["lfs"]["oid"] for e in entries if "lfs" in e}
    repo = ("datasets/" if kind == "datasets" else "") + name
    for remote, local in paths.items():
        dest = Path("data") / local
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        if not dest.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(tmp),
                            f"https://huggingface.co/{repo}/resolve/{revision}/{remote}"], check=True)
        with (dest if dest.exists() else tmp).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[remote]:
                raise ValueError(remote)
        if not dest.exists():
            tmp.replace(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        fetch("datasets", "danjacobellis/musdb18HQ", "7950781147516a3b1411310274175ff98ab8f062", "data",
              {f"data/validation-{i:05}-of-00022.parquet": f"{i}.parquet" for i in range(22)})
    elif sys.argv[1] == "teacher":
        fetch("models", "Best-Practice/spleeter-4stems-onnx", "486643021f18a4d057d282fff1d11b89a30e9887", "",
              {f"{s}.onnx": f"spleeter/{s}.onnx" for s in ("vocals", "drums", "bass", "other")})
    else:
        raise SystemExit("use test or teacher")
