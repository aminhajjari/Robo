#!/bin/bash
#SBATCH --job-name=arcgym_test
#SBATCH --account=def-arashmoh_gpu
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/gkianfar/Amin/Robotic/outputs/logs/%x-%j.out
#SBATCH --error=/home/gkianfar/Amin/Robotic/outputs/logs/%x-%j.err

# ---------- paths ----------
ROOT=/home/gkianfar/Amin/Robotic
REPO=$ROOT/Robo
VENV=$ROOT/venv
mkdir -p $ROOT/outputs/logs

# ---------- environment ----------
module load python/3.10
source $VENV/bin/activate

# the venv must be the one on this cluster, not a copy from NIBI
if [ "$(which python)" != "$VENV/bin/python" ]; then
  echo "ERROR: python is $(which python), expected $VENV/bin/python. Rebuild the venv on Vulcan."
  exit 1
fi

# manylinux shim (the cluster Python disables manylinux tags)
export PYTHONPATH=$ROOT/shim:$PYTHONPATH

# Isaac Sim licence / telemetry prompts must be answered non-interactively
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y

# caches stay inside the project folder (home quota is small, check diskusage_report)
export XDG_CACHE_HOME=$ROOT/.cache
export XDG_DATA_HOME=$ROOT/.local_share
mkdir -p $XDG_CACHE_HOME $XDG_DATA_HOME

cd $REPO

echo "=== NODE / GPU"
hostname
date
nvidia-smi

echo "=== PYTHON CHECK"
python - <<'EOF'
import torch, numpy
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("numpy", numpy.__version__)
EOF

echo "=== SCRIPT HELP"
timeout 300 python scripts/arc_env_rl.py --help > /dev/null
echo "HELP EXIT CODE: $?"

# NOTE: a mode flag (--train / --test) is required. With no mode flag the
# script starts keyboard teleoperation and never exits on a compute node.
echo "=== TEST: 1 env, short training (3 episodes)"
timeout -k 60 50000 python -u scripts/arc_env_rl.py --num_envs 1 --train --headless --stop_after_episodes 3 --seed 42 "$@"
echo "TEST EXIT CODE: $?"   # 0 = ok, 124 = hit the timeout

echo "=== DONE"
date
