# LvW-Stems

## 2026-12-16 — project review

The requested rules file was missing. The user initially approved the sibling conventions and then supplied the full rules. Paused for plan approval.

Read stem-player's README and docs/PARITY.md. There is no docs/PROGRESS.md on main. Both devices use the same local Demucs worker and WASM fallback. The server serves static files only. Created a worktree on branch lvw-stems from ae70b63. No player changes or pushes.

Reviewed Fleet-2's progress log, pinned teacher, resumable labels, filtering and separate test stage. Found 7,144 cached FMA audio files. Eligibility needs individual license checks. The M4 has 16 GB of RAM.

Before the full rules arrived, a local job generated 512 Demucs pseudo-label files. Isolated these and their generator in ignored data/excluded-htdemucs. Exclude from training and publication. No student training, uploads or Modal runs in this session. The maintainer specifies scientific use for the weights (facebookresearch/demucs issues 327 and 508). Proposed substitute pending approval is Spleeter 4stems (JOSS 02154).

Zenodo returned HTTP 403. One test archive mirror contains MP3s and is ineligible. A second mirror's first shard needs verification. No test set frozen or baseline measured yet.

## 2026-12-17 — approval and test preparation

Approved Spleeter 4stems, htdemucs evaluation only, M4 local compute, $0 Modal planned. The house rules are now present and were read. The first lossless mirror shard contains 44.1 kHz stereo WAVs in the original test paths. Freeze all 50 tracks before measuring full-track energy-ratio SDR per stem, averaged over tracks. Gate on every stem's mean relative to the baseline.

## 2026-12-17 — pre-training compatibility check

Installed the project uv environment on SDrive. Verified the four pinned Spleeter fp32 graph hashes. Implemented run.sh and the test loader and scorer. A temporary random 9,497,472-parameter network exported to 18,998,635 bytes fp16 and 9,597,386 bytes int8. Both ran in Playwright Chromium 160 with Metal, Apple shader-f16, ORT WebGPU and CPU fallback disabled. Warm graph calls took 42.8 and 45.5 ms respectively. These are compatibility probes only, excluded from release and end-to-end timing.

## 2026-12-17 — test set frozen

Verified all 22 validation shards in danjacobellis/musdb18HQ at revision 7950781147516a3b1411310274175ff98ab8f062. Extracted only original test/ paths, 50 songs, 250 stereo 44,100 Hz 16-bit WAVs, 12,470.981 seconds of music. Locked file hashes in test-sha256.json. Started evaluation of the pinned 955717e8 htdemucs checkpoint (no shifts, 25% overlap) and Spleeter-only FMA target generation. Training is blocked on complete baseline results.

## 2026-12-17 — integration in progress

The player branch adds a shared WebGPU worker path and explicit same-origin fallback using onnxruntime-web in Node. Verified a server-side fp16 probe. The locked TypeScript 7 compiler made npm ci and typescript-eslint fail before source checks. Pinned TypeScript 6.0.3 to satisfy the installed linter. The full browser timing probe was stopped during heavy memory pressure, and will be run after training. Modal listed 26 volumes, none matching stems. No cloud compute used.

## 2026-12-17 — player unit checks

npm run verify passed with 56 tests including stereo overlap-add across a partial last chunk. Formatted two existing quote pairs in the rolling release workflow to satisfy the project's Prettier command. No release workflow behavior changed.

## 2026-12-17 — browser fallback and model tests

The deterministic export/reconstruction self-check passed. Playwright on the player build forced the local model fetch to fail. Both v1 and v2 sent zero requests to the inference endpoint without consent, then sent one chunk and saved a song after consent. This test used probe weights and measures routing only.

## 2026-12-17 — Spleeter targets complete

The first 1,024 selected FMA IDs had 1,019 distinct source hashes. Regenerated the manifest, excluding repeated hashes and replacing those five selections. Verified 1,024 distinct hashes, 928 CC BY and 96 CC0. The first 992 are for training (899 CC BY, 93 CC0, 11,862.61 seconds). The final 32 are for checkpoint selection. The initial data pass took 1,320.34 seconds, peak footprint 1,365,641,256 bytes. The cached deduplication pass took 22.71 seconds.

## 2026-12-17 — baseline, training and export

The 50-song baseline completed in 1,622.27 seconds, peak footprint 5,292,888,000 bytes. While the wrapper was running it was edited, causing a shell error after scoring. Verified both sets of 50 per-track results independently against the frozen manifest. Reran both scoring stages from their caches successfully.

MPS training completed 6,000 steps, 8 excerpts per batch and 64 frames per excerpt in 256.59 seconds with peak footprint 4,846,604,032 bytes. Step 5,500 had the lowest validation loss, 0.71331. No Modal spending. Exported 19,014,539-byte fp16 and 9,629,674-byte weight-only int8 ONNX files. Both passed PyTorch parity checks on CPU and WebGPU.

## 2026-12-17 — gate

Full-track mean SDR for vocals, drums, bass and other, then the mean, in dB

- htdemucs 8.70 / 9.94 / 8.71 / 6.19 / 8.38
- LvW-Stems fp16 2.72 / 3.53 / 2.05 / 1.91 / 2.55

All four stems failed the 2.00 dB gate. The student evaluation took 139.09 seconds. The M4 Chromium 160 WebGPU run on 180 seconds of FMA track 614 took 15.54 seconds with local weights, RTF 0.0863. Shifted joins nulled exactly on all stems. Peak mixture residual 1.86e-7. Trained server fallback passed on both devices, including the no-consent case. Release as experimental.

## 2026-12-17 — pull request

Opened https://github.com/Gitguy268/stem-player/pull/32 and left it unmerged. Fetched and checked the branch against local commit 3da5d11. npm ci and npm run verify passed from a clean install.

## 2026-12-17 — publication

Published the fp16 and weight-only int8 student and measured results to https://huggingface.co/Lucasgitguy-co/LvW-Stems at 28f5c09a028692230ed783438f9815082534c291. The card identifies the failed quality gate. The source and release metadata exclude recordings, target masks and third-party weights.

## 2026-12-17 — release verification

Verified GitHub main at 42e0769 by fetching it. The model CI passed. Both public ONNX files matched the local bytes. A new Chromium profile fetching fp16 from Hugging Face split the same 180 seconds in 33.81 seconds, RTF 0.18785, with zero difference at all shifted joins. The player link check initially tried to contact localhost. Changed that local address to inline code. A concurrent local FFT unit run took longer than the default 5-second timeout, so that one functional test gets 30 seconds. The browser speed gate remains unchanged.
