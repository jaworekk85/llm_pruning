#!/usr/bin/env bash
# Freeze the ICML 2027 confirmation protocol (docs/projects/icml2027_test_protocol.md). Runs no model.
# Writes screen + back-patching protocols from the validation twins and fingerprints the plan; refuses to
# overwrite, refuses a dirty tree (the frozen files must point at a commit).
set -euo pipefail
cd "$(dirname "$0")/../.."
. .venv/bin/activate
. experiments/icml2027/test_protocol_specs.sh
[ -z "$(git status --porcelain)" ] || { echo "Commit everything before freezing"; exit 1; }
[ ! -e $F ] || { echo "$F exists: protocol already frozen"; exit 1; }
mkdir $F
for name in $SCREENS; do
    python $S/run_composition_screen.py --config $P/${name}_validation.json --freeze-protocol $F/${name}_screen.json
done
while IFS='|' read -r name keep pair own foreign; do
    python $S/run_composition_backpatch.py --config $P/${name}_validation.json --experiment-name unused \
        --mode composed --retained $keep --pairs $pair --vector-config $C/$own.json \
        --foreign-vector-config $C/$foreign.json --seeds $SEEDS --freeze-backpatch-protocol $F/${name}_backpatch.json
done <<< "$BACKPATCH"
python - <<'PY'
import hashlib, json, subprocess, datetime, pathlib
p = pathlib.Path("configs/experiments/icml2027/test_protocol")
files = sorted(str(f) for f in p.rglob("*.json") if f.name != "freeze_manifest.json")
json.dump({"frozen_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "sha256": {f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() for f in files}},
          open(p / "frozen/freeze_manifest.json", "x"), indent=2)
PY
echo "Frozen in $F. Commit it before running run_test_protocol.sh."
