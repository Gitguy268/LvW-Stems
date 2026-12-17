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
