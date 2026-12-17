"""Small deterministic checks, independent of external data and teacher downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch
from labels import allowed
from model import Stems, FRAMES, STEP, HOP
from export import export
from separate import Student

torch.set_num_threads(2)
torch.manual_seed(42)
assert allowed("https://creativecommons.org/licenses/by/4.0/")
assert allowed("http://creativecommons.org/publicdomain/zero/1.0/")
for suffix in ("by-sa", "by-nc", "by-nd", "by-nc-sa", "by-nc-nd"):
    assert not allowed(f"https://creativecommons.org/licenses/{suffix}/4.0/")
assert not allowed("https://example.com/creativecommons.org/licenses/by/4.0/")
tracks = json.loads(Path("test-sha256.json").read_text())
assert len(tracks) == 50 and all(len(t["files"]) == 5 for t in tracks.values())
with TemporaryDirectory() as tmp:
    export(Stems(), torch.rand(1, FRAMES, 1024, 2), Path(tmp))
    x = torch.randn(2, (STEP + 1) * HOP + 7) * .1
    student = Student(Path(tmp) / "lvw-stems-fp16.onnx")
    y = student(x)
    torch.testing.assert_close(y.sum(0), x, atol=1e-6, rtol=0)
    torch.testing.assert_close(student(x, step=128), y, atol=1e-5, rtol=0)
