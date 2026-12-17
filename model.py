"""Band-split mask network. Time is the only axis with cross-frame dependencies."""
import torch
from torch import nn

FRAMES = 256
GUARD = 32
HOP = 1024
FFT = 4096
STEP = FRAMES - 2 * GUARD


class TimeBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.conv = nn.Conv2d(512, 512, (1, 3), padding=(0, dilation), dilation=(1, dilation))
        self.mix = nn.Sequential(nn.SiLU(), nn.Linear(512, 512))

    def forward(self, x):
        z = self.norm(x).transpose(1, 2).unsqueeze(2)
        return x + self.mix(self.conv(z).squeeze(2).transpose(1, 2))


class Stems(nn.Module):
    def __init__(self):
        super().__init__()
        self.band = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.encode = nn.Sequential(nn.Linear(2048, 512), nn.LayerNorm(512))
        self.blocks = nn.Sequential(*(TimeBlock(d) for d in (1, 2, 4, 8, 4, 2, 1)))
        self.expand = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 2048))
        self.head = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))

    def forward(self, features):
        b, t = features.shape[:2]
        bands = self.band(features.reshape(b, t, 32, 64).to(self.band[0].weight.dtype))
        frames = self.blocks(self.encode(bands.flatten(2)))
        context = self.expand(frames).reshape_as(bands)
        scores = self.head(torch.cat([bands, context], -1))
        return scores.reshape(b, t, 1024, 4).float().softmax(-1)


def features(mag):
    left, right = torch.log1p(mag).unbind(-1)
    return torch.stack([(left + right) * .5, (left - right).abs()], -1)
