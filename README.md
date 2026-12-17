---
license: mit
library_name: onnx
pipeline_tag: audio-to-audio
tags:
- music-source-separation
- webgpu
- onnx
---

# LvW-Stems

LvW-Stems splits stereo music into vocals, drums, bass and other. It predicts one mask per stem and shares that mask across the stereo channels. The browser handles the Fourier transforms and recombination. The [stem-player integration](https://github.com/Gitguy268/stem-player/pull/32) uses the same worker for the handheld and the speaker.

## Results

The model failed the separation quality gate on all four stems. It passed the WebGPU speed, model size and chunk boundary tests. Use it as an experimental separator. Expect leakage between instruments, particularly bass and drums.

Mean full-track stereo SDR in dB across all 50 MUSDB18-HQ test songs is shown below. The allowed shortfall was 2.00 dB per stem.

| Stem | htdemucs | LvW-Stems fp16 | Shortfall |
| --- | ---: | ---: | ---: |
| Vocals | 8.70 | 2.72 | 5.98 |
| Drums | 9.94 | 3.53 | 6.41 |
| Bass | 8.71 | 2.05 | 6.66 |
| Other | 6.19 | 1.91 | 4.28 |
| Mean | 8.38 | 2.55 | 5.83 |

For each song and stem, the scorer computes 10 log10 of reference energy divided by squared error energy across both channels, adding 1e-7 to each energy. Songs receive equal weight. The htdemucs baseline used checkpoint 955717e8, no random shifts and 25% overlap. The student ran through ONNX Runtime on the CPU for this test.

In Playwright Chromium 160.0.8195.19 on an Apple M4 with 16 GB of memory, WebGPU separated 180 seconds of FMA track 614 in 15.54 seconds. The real-time factor was 0.086 against a limit of 0.5. Timing included worker startup, locally served fp16 weights, model initialization, transforms, inference and stereo reconstruction. It excluded internet download, audio decoding and library storage. CPU fallback was disabled. A second run fetching the model from Hugging Face took 33.81 seconds, a real-time factor of 0.188. The two runs were under different system loads.

The null test moved the chunk grid by 65,536 samples. Both channels of every stem matched sample for sample in the 4,096-sample windows around all 40 joins. The peak absolute error between the sum of the stems and the mixture was 1.86e-7. This checks boundary artifacts numerically. There was no listening panel.

## Formats

| ONNX file | Bytes | Mean absolute mask error on CPU | Mean absolute mask error on WebGPU |
| --- | ---: | ---: | ---: |
| lvw-stems-fp16.onnx | 19,014,539 | 0.0000524 | 0.0004505 |
| lvw-stems-int8.onnx | 9,629,674 | 0.0010162 | 0.0008997 |

The comparisons use the same 256-frame FMA excerpt and the original PyTorch checkpoint. Both models have float32 inputs and outputs. The int8 variant stores quantized weights and uses float32 activations. Only fp16 was tested on the full MUSDB18-HQ split and timed in the player.

## Training

The first 992 distinct FMA recordings in the manifest provided 3.295 hours of excerpts, 899 under CC BY and 93 under CC0. Another 32 recordings were held out for checkpoint selection. The network trained from scratch for 6,000 AdamW steps on the M4. The lowest validation loss occurred at step 5,500. Selection used Spleeter targets only.

## Install

Download [fp16](https://huggingface.co/Lucasgitguy-co/LvW-Stems/resolve/main/lvw-stems-fp16.onnx) or [int8](https://huggingface.co/Lucasgitguy-co/LvW-Stems/resolve/main/lvw-stems-int8.onnx). The [source repository](https://github.com/Gitguy268/LvW-Stems) includes a Python decoder in `separate.py`. Use Python 3.12 and uv. FFmpeg is needed for the FMA preparation step.

```sh
git clone https://github.com/Gitguy268/LvW-Stems
cd LvW-Stems
./run.sh install
.venv/bin/python check.py
```

## Model interface

The band-split network has 9,497,472 learned parameters. It groups 1,024 bins into 32 bands. Seven temporal convolution blocks share information across the bands. The network predicts a softmax over the four stems at each bin. It retains the mixture phase and extends each frame's mean mask above 11.025 kHz. This limits how precisely it can separate overlapping instruments and high frequencies.

Use 44,100 Hz stereo, a periodic Hann window of 4,096 samples, a hop of 1,024 and an unscaled forward FFT. For each of the first 1,024 bins take the natural logarithm of one plus the magnitude in each channel. Feed their mean and absolute difference as the last axis of `features`, a float32 tensor of shape `[1, 256, 1024, 2]`. The float32 output `masks` has shape `[1, 256, 1024, 4]` in vocals, drums, bass, other order.

Each chunk includes 32 frames of context at each end. Use zero padding at song boundaries. Apply the masks to the complex mixture and synthesize with normalized Hann overlap-add. Keep the centre 192 hops and advance by that amount. The worker processes chunks in sequence. The player retains the finished tracks for seeking.

## Sources and licences

- [Spleeter 4stems](https://doi.org/10.21105/joss.02154) supplied the pseudo-stems. Its authors describe the pretrained models as MIT licensed. The [ONNX conversion](https://huggingface.co/Best-Practice/spleeter-4stems-onnx) is Apache-2.0. Training targets were squared-magnitude ratio masks combined across channels using mixture energy.
- [Free Music Archive](https://github.com/mdeff/fma) supplied the music. Each selected recording is CC BY or CC0. Metadata is CC BY 4.0. See `credits.json` for individual licences, public credits and source hashes.
- [MUSDB18-HQ](https://doi.org/10.5281/zenodo.3338373) is restricted to educational and noncommercial research use. This project used the test split for evaluation only. No MUSDB audio was used for training or checkpoint selection.
- [htdemucs](https://github.com/facebookresearch/demucs/issues/327) was the evaluation baseline. Demucs code is MIT. Its maintainer restricts the pretrained weights to scientific use. No Demucs outputs entered student training.

## Reproduce

From the source checkout, use FMA's original `raw_tracks.csv` and full-length recordings named by numeric track ID. The test loader verifies the pinned mirror's shard hashes and all 250 original WAV hashes. Only the original test paths are accepted. Run the browser check from a built stem-player checkout with Playwright Chromium installed and a stereo song at least three minutes long.

```sh
./run.sh test-data
./run.sh baseline
./run.sh data /path/to/raw_tracks.csv /path/to/fma-audio 1024
./run.sh train 6000
./run.sh export
./run.sh eval
./run.sh browser /path/to/stem-player /path/to/song.mp3
```
