#!/bin/bash
set -euo pipefail
source /home/boni/ai/envs/dgx-dl/bin/activate
export PYTHONPATH="/home/boni/projects/graphbind/.cache/discovery/vendor/python:/home/boni/projects/graphbind/.cache/discovery/vendor/PF-RPN:${PYTHONPATH:-}"
cd /home/boni/projects/graphbind
exec python -m experiments.run_bulk_labeling
