# Sourced by every PLGrid job (docs/plgrid_handoff.md). Adjust the module lines once per cluster.
# Athena (x86_64, A100) and Helios (aarch64, GH200) need SEPARATE virtualenvs: never share .venv between them.
: "${SCRATCH:?SCRATCH is not set (PLGrid sets it on login and compute nodes)}"
case "$(uname -m)" in
    x86_64)  export LLMP_VENV="$HOME/venvs/llmp-x86" ;;   # Athena
    aarch64) export LLMP_VENV="$HOME/venvs/llmp-arm" ;;   # Helios
esac
# module load <Python 3.11 module> <CUDA 12.x module>   # find with: module spider Python ; module spider CUDA
export HF_HOME="$SCRATCH/hf_home"                       # model weights live on scratch, never in $HOME or the repo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # compute nodes: cache only; downloads happen on login node
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
[ -d "$LLMP_VENV" ] && . "$LLMP_VENV/bin/activate"
