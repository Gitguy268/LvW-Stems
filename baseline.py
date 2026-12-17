import torch
from demucs.apply import apply_model
from demucs.hf import load_safetensors_model
from huggingface_hub import hf_hub_download

STEMS = ("vocals", "drums", "bass", "other")
SR = 44100
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class Baseline:
    def __init__(self):
        path = hf_hub_download("adefossez/HTDemucs", "955717e8.safetensors",
                               revision="cbc8a9b1a87023b7fd74e7b3412e6321c0eab003")
        self.model = load_safetensors_model(path).eval().to(DEVICE)
        self.order = [self.model.sources.index(s) for s in STEMS]

    @torch.no_grad()
    def __call__(self, track):
        ref = track.mean(0)
        scale = ref.std().clamp_min(1e-6)
        mix = (track - ref.mean()) / scale
        pred = apply_model(self.model, mix[None], shifts=0, device=DEVICE, overlap=.25)
        return pred[0, self.order].cpu() * scale + ref.mean()
