#!/bin/bash
# Run on a LOGIN node (compute nodes are offline), inside tmux/screen. Resumable. Qwen2.5 is not gated: no token needed.
# Never pass a token on the command line or write it to a file in the repo.
set -euo pipefail
. "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
for spec in "Qwen/Qwen2.5-14B-Instruct cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8" \
            "Qwen/Qwen2.5-32B-Instruct 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"; do
    set -- $spec
    python - "$1" "$2" <<'PY'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
print("cached", sys.argv[1], sys.argv[2], path)
PY
done
du -sh "$HF_HOME"
