#!/usr/bin/env bash
# Runs the whole 01_baseline.ipynb on a Linux GPU server in the background.
# Survives SSH disconnects; cell outputs are saved to 01_baseline_executed.ipynb after every cell.
# Re-running the script continues where it stopped: finished experiments (JSON in results/) are skipped
# and the final training resumes from its last checkpoint.
#
#   bash run_on_server.sh            # normal start
#   FORCE=1 bash run_on_server.sh    # start even if the GPU has little free memory
set -euo pipefail
cd "$(dirname "$0")"

# 1) Python virtual environment with the dependencies
if [ ! -d .venv ]; then
    python3 -m venv .venv || { echo "Could not create a venv. Ask the admin to install python3-venv (sudo apt install python3-venv)."; exit 1; }
fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -m ipykernel install --user --name kazner --display-name "KazNER (venv)" > /dev/null

# 2) GPU check — the server is shared (ollama models of other projects use the same GPU)
python - <<'EOF'
import os, subprocess, sys
import torch
if not torch.cuda.is_available():
    sys.exit("PyTorch does not see the GPU. Check `nvidia-smi` and the CUDA driver.")
free, total = torch.cuda.mem_get_info(0)
print(f"GPU: {torch.cuda.get_device_name(0)} | free {free / 1e9:.1f} GB of {total / 1e9:.1f} GB")
if free < 6e9 and os.environ.get("FORCE") != "1":
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    sys.exit("Less than 6 GB of GPU memory is free (other services are using it). "
             "Do not stop other projects' services yourself — agree on a time with their owners, "
             "or start anyway with FORCE=1 at your own risk.")
EOF

# 3) Run the notebook in the background
export KAZNER_PROFILE="${KAZNER_PROFILE:-full}"
export TQDM_MININTERVAL=30
nohup papermill 01_baseline.ipynb 01_baseline_executed.ipynb -k kazner --log-output > run.log 2>&1 &
PID=$!
echo "$PID" > run.pid
echo "Started, PID $PID (profile $KAZNER_PROFILE)"
echo "Follow the log:   tail -f run.log"
echo "Progress:         ls results/hparams_v2 results/learning_curve_v2 results/final"
echo "GPU usage:        nvidia-smi"
echo "Stop:             kill \$(cat run.pid)"
