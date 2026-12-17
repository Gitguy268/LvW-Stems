"""Publish an allowlist of student files after evaluation, including failed gates."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

repo = "Lucasgitguy-co/LvW-Stems"
api = HfApi()
if api.whoami()["name"] != repo.split("/")[0]:
    raise RuntimeError("Unexpected Hub account")
report = json.loads(Path("student.json").read_text())
exports = json.loads(Path("artifacts/export.json").read_text())
if report["tracks"] != 50 or report["model"] != exports["fp16"]["sha256"]:
    raise ValueError("The score must match this export")
files = [Path(name) for name in ("README.md", "LICENSE", "NOTICE", "credits.json", "baseline.json",
                                 "student.json", "browser.json", "selection.json", "artifacts/export.json")]
for precision in ("fp16", "int8"):
    path = Path(f"artifacts/lvw-stems-{precision}.onnx")
    if hashlib.sha256(path.read_bytes()).hexdigest() != exports[precision]["sha256"]:
        raise ValueError(path)
    files.append(path)
if not all(f.is_file() for f in files):
    raise FileNotFoundError("Incomplete publication")
api.create_repo(repo, exist_ok=True)
commit = api.create_commit(repo_id=repo, operations=[
    CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files
], commit_message="Publish evaluated LvW-Stems ONNX exports and results")
print(commit.commit_url)
