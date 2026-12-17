import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
import torch
from model import FRAMES, Stems, features


def quantize(path, dest):
    # Dequantize constant weights only. Activations stay float32.
    graph_model = onnx.load(path)
    graph = graph_model.graph
    for tensor in list(graph.initializer):
        w = numpy_helper.to_array(tensor)
        if w.ndim not in (2, 4) or w.size < 4096:
            continue
        axis = w.ndim - 1 if w.ndim == 2 else 0
        scale = np.maximum(np.abs(w).max(tuple(i for i in range(w.ndim) if i != axis)) / 127, 1e-10)
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.round(w / scale.reshape(shape)).clip(-127, 127).astype(np.int8)
        name = tensor.name
        inputs = [name + suffix for suffix in ("_int8", "_scale", "_zero")]
        graph.initializer.remove(tensor)
        for key, arr in zip(inputs, (q, scale, np.zeros_like(scale, dtype=np.int8))):
            graph.initializer.append(numpy_helper.from_array(arr, key))
        graph.node.insert(0, helper.make_node("DequantizeLinear", inputs, [name], axis=axis))
    onnx.save(graph_model, dest)


def export(net, x, folder):
    net.eval()
    expected = net(x).detach().numpy()
    count = sum(p.numel() for p in net.parameters())
    assert 5e6 <= count <= 15e6
    print(count, flush=True)
    stats = {"parameters": count}
    for precision in ("fp16", "int8"):
        path = folder / f"lvw-stems-{precision}.onnx"
        model = copy.deepcopy(net).half() if precision == "fp16" else net
        torch.onnx.export(model, x, path, input_names=["features"], output_names=["masks"],
                          dynamo=False, opset_version=17, external_data=False)
        if precision == "int8":
            quantize(path, path)
        onnx.checker.check_model(str(path))
        ops = sorted({n.op_type for n in onnx.load(path).graph.node})
        print(ops, flush=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        pred = session.run(None, {"features": x.numpy()})[0]
        delta = np.abs(pred - expected)
        stats[precision] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                mean_abs=float(delta.mean()), max_abs=float(delta.max()))
        print(stats[precision], flush=True)
        assert path.stat().st_size <= 40_000_000 and np.isfinite(pred).all()
        assert delta.mean() < (.001 if precision == "fp16" else .01)
    (folder / "export.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    net = Stems()
    net.load_state_dict(torch.load("data/student.pt", map_location="cpu", weights_only=True))
    sample = Path("data/spleeter-fma") / (json.loads(Path("credits.json").read_text())[0]["track_id"] + ".npy")
    export(net, features(torch.tensor(np.load(sample)[:FRAMES, :, :2]).float())[None], Path("artifacts"))
