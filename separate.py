"""Reference overlap-add decoder for the browser graph."""
import hashlib
from pathlib import Path
import onnxruntime as ort
import torch
from torch.nn.functional import pad
from model import FFT, HOP, FRAMES, GUARD, STEP, features


class Student:
    def __init__(self, path="artifacts/lvw-stems-fp16.onnx"):
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    @torch.no_grad()
    def __call__(self, track, step=STEP):
        length = track.shape[-1]
        window = torch.hann_window(FFT)
        out = torch.empty(4, 2, length)
        for start in range(0, length, step * HOP):
            first = start - GUARD * HOP
            last = first + (FRAMES - 1) * HOP + FFT
            audio = pad(track[:, max(first, 0):last], (max(-first, 0), max(last - length, 0)))
            spec = torch.stft(audio, FFT, HOP, window=window, center=False, return_complex=True).permute(2, 1, 0)
            x = features(spec[:, :1024].abs())[None].contiguous()
            masks = torch.from_numpy(self.session.run(None, {"features": x.numpy()})[0][0])
            high = masks.mean(1, keepdim=True).expand(-1, 1025, -1)
            y = spec[..., None] * torch.cat([masks, high], dim=1)[:, :, None]
            frames = torch.fft.irfft(y.permute(3, 2, 0, 1), n=FFT) * window
            # Periodic Hann squared sums to 1.5 at 75% overlap. Keep only the interior.
            block = sum(frames[:, :, GUARD-k:GUARD-k+step, k*HOP:(k+1)*HOP] for k in range(4)) / 1.5
            n = min(length-start, step * HOP)
            out[..., start:start+n] = block.flatten(2)[..., :n]
        return out
