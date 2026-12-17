#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/.cache/uv" HF_HOME="$PWD/.cache/hf" PYTORCH_ENABLE_MPS_FALLBACK=1
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p data logs artifacts
case "${1:-}" in
  install)
    uv venv --allow-existing --python 3.12 .venv
    uv pip install --link-mode copy -r requirements.txt ;;
  test-data)
    python fetch.py test
    python freeze.py ;;
  baseline) /usr/bin/time -l python eval.py baseline ;;
  data)
    python fetch.py teacher
    python labels.py "${2:?raw_tracks.csv}" "${3:?FMA audio directory}" "${4:-1024}" ;;
  train)
    test -f baseline.json
    /usr/bin/time -l python train.py "${2:-6000}" ;;
  export) python export.py ;;
  eval) /usr/bin/time -l python eval.py student ;;
  browser)
    export LVW_MODEL="$PWD/artifacts/lvw-stems-fp16.onnx"
    node "${2:?player checkout}/scripts/check-lvw.mjs" "${3:?stereo song}" | tee browser.json ;;
  publish)
    if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
      export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
    fi
    python publish.py ;;
  *) echo 'install | test-data | baseline | data | train | export | eval | browser | publish' >&2; exit 2 ;;
esac
