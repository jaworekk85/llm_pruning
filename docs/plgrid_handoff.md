# PLGrid handoff: Qwen2.5-14B / 32B (scaling section of the ICML 2027 paper)

Goal: repeat the core composition-under-pruning results on larger models. The steps are discovery, then validation,
then a frozen test section added to `docs/projects/icml2027_test_protocol.md`. Nothing here opens the test split.
General server setup and repo rules: `docs/server_handoff.md`, `AGENTS.md`.

## Which machine

| | Athena (Cyfronet) | Helios (Cyfronet) |
|---|---|---|
| GPU | A100 (check whether 40 or 80 GB) | GH200, about 96 GB HBM |
| CPU arch | x86_64 | **aarch64 (ARM)**: separate venv, ARM PyTorch wheels |
| 14B (29.5 GB bf16) | fits on 40 GB | fits |
| 32B (65.5 GB bf16) | only on 80 GB | fits |

- The code loads a model on **one GPU** (`models.load_model`, no `device_map`). That means 32B needs an 80–96 GB card.
- Multi-GPU (72B) is not supported yet.
- Preference: Helios for both models. If the grant only has Athena A100-40GB, run 14B there and request GH200 for 32B.

## One-time setup (login node)

1. Repo: `git clone` into `$HOME` (or group storage). Set `export LLMP_REPO=<path>`.
2. Environment:
   - In `experiments/icml2027/plgrid/env.sh`, set the `module load` lines for Python 3.11 and CUDA 12.x
     (`module spider Python`, `module spider CUDA`).
   - Then create the venv named in `env.sh`:
     - Athena: `python -m venv $HOME/venvs/llmp-x86`, then `pip install -r requirements-cuda-cu124.txt`.
     - Helios: `python -m venv $HOME/venvs/llmp-arm`, then install an aarch64 CUDA build of torch. Use the
       cluster's PyTorch module or the `cu126` wheel index. Verify that `torch.cuda.is_available()` is true on a
       GH200 node.
   - Then `pip install -e '.[dev]'` and check `python -m pytest -q -x` (CPU is enough).
3. Results:
   - `results/` is ignored. Put it on scratch with `ln -s $SCRATCH/llmp_results results`.
   - Check scratch retention, and copy finished runs to group storage or back to our server regularly.
4. Datasets (deterministic; rebuild, do not copy). Run in the repo:
   ```bash
   python experiments/icml2027/build_controlled_composition.py --output-dir results/composition_lookup_v1 --family lookup_lookup --groups-per-split 128 --seed 2027 --namespace composition_v1 --items 4
   python experiments/icml2027/build_controlled_composition.py --output-dir results/composition_add_directb_v1 --family lookup_add --groups-per-split 128 --seed 2027 --namespace composition_v1 --items 4 --question-style direct_b_v1
   sha256sum results/composition_{lookup,add_directb}_v1/records.jsonl   # must start 581e54ee6c319975 / 8a48789677d3cfee
   ```
   A different hash means a different dataset. Stop and compare the environment before running anything.
5. Model weights:
   - Run `bash experiments/icml2027/plgrid/download_models.sh` in tmux on the login node. It is resumable and puts
     about 95 GB into `$SCRATCH/hf_home`.
   - Revisions are pinned in the script and the configs.
   - Qwen is not gated, so no HF token is needed. Never put a token in a file or command line.
6. Account: `export PLG_ACCOUNT=<grant>-gpu-gh200` (or `-gpu-a100`) and `PLG_PARTITION=plgrid-gpu-gh200` (or
   `plgrid-gpu-a100`). Check the exact names with `hpc-grants` / `sacctmgr show assoc user=$USER`.

## Jobs, in order

- Submit with `experiments/icml2027/plgrid/submit.sh <hours> <name> <command>`.
- Configs live in `configs/experiments/icml2027/plgrid/`, as `{qwen14b,qwen32b}_{lookup,add}_*.json`.
- GPU-hour figures are rough. They are scaled from L4 timings (Qwen 7B: about 11 min per pruned condition, about
  15 min per back-patching run) to A100-80/GH200.

| # | Job | Command (scripts in `experiments/icml2027/`) | 14B h | 32B h |
|---|---|---|---|---|
| 0 | Smoke: tests, 8-group dense + keep .5, one back-patch gap | `plgrid/smoke.sh qwen14b` (then `qwen32b`) | 0.5 | 1 |
| 1 | Dense discovery baseline, both tasks (gate: composed and atomic accuracy ≥ .9) | `run_composition_screen.py --config …_wanda_curve_discovery.json --baseline-only` | 0.3 | 0.7 |
| 2 | Discovery Wanda curve, keep 1/.8/.7/.6/.5/.4, seed 11, both tasks | `run_composition_screen.py --config …_wanda_curve_discovery.json` | 1.5 | 3.5 |
| 3 | **Decision** (with the user): keep fraction(s) where atomic damage is small and composed damage is visible | none | | |
| 4 | Discovery back-patching sweep at the chosen keep, both tasks (48 layers for 14B, 64 for 32B) | `run_composition_backpatch.py --config …_wanda_curve_discovery.json --retained K --gaps 4 8 12 16 --stride 4` | 1.5 | 4 |
| 5 | **Decision**: layer pair T:S from discovery | none | | |
| 6 | Validation Wanda curve, 3 seeds, then margins + margin analysis (`compute_composition_margins.py`, `analyze_composition_margins.py`) | `…_wanda_curve.json` | 3 | 7 |
| 7 | Validation back-patching, frozen pair, held-out discovery vectors and controls, seeds 23/37 | `run_composition_backpatch.py --config …_wanda_curve.json --pairs T:S --vector-config …_wanda_curve_discovery.json --foreign-vector-config <other task>_discovery.json` | 1 | 2.5 |
| 8 | Optional: AWQ 4/3-bit discovery | `…_awq_discovery.json` | 1.5 | 4 |
| 9 | Freeze the 14B/32B section of the test protocol (user approval), then test screens, margins, back-patching and confirmation | same pattern as `run_test_protocol.sh` | 2 | 5 |
| | **Total** | | **≈11** | **≈28** |

- Need: about 40 GPU-h.
- Request: **300–500 GPU-h**. That covers reruns, debugging and slower-than-expected nodes, and possibly Llama-3.1-70B
  or Qwen 72B if multi-GPU loading is added.
- Every job writes `manifest.json` and `summary.md` in `results/<name>/`. Never reuse a result name; use `_002` etc.

## Rules carried over

- Discovery picks keep fractions and layer pairs. Validation confirms them. Test runs only after a frozen,
  committed protocol.
- Same seeds (11/23/37), composed calibration, 128 groups and prompt policy (`tokenizer_chat_v1`) as Qwen 7B.
- Results logging: add rows to `docs/projects/icml2027_results.md`, as on our server.
