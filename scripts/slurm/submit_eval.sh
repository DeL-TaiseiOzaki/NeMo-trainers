#!/bin/bash
# Submit evaluation job to Slurm
set -euo pipefail

CONFIG_PATH=${1:?"Usage: $0 <config_path> [checkpoint_path] [job_name] [num_gpus]"}
CHECKPOINT=${2:-""}
JOB_NAME=${3:-"eval"}
NUM_GPUS=${4:-1}

CHECKPOINT_ARG=""
if [[ -n "${CHECKPOINT}" ]]; then
    CHECKPOINT_ARG="--checkpoint ${CHECKPOINT}"
fi

echo "Submitting evaluation job..."
echo "Config: ${CONFIG_PATH}"
echo "Checkpoint: ${CHECKPOINT:-'(from config)'}"

sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${NUM_GPUS}
#SBATCH --gpus-per-node=${NUM_GPUS}
#SBATCH --time=4:00:00
#SBATCH --output=outputs/logs/${JOB_NAME}-%j.out
#SBATCH --error=outputs/logs/${JOB_NAME}-%j.err

# Load base environment
source scripts/slurm/templates/base_slurm.sh

# Run evaluation
uv run src/nemo_trainers/evaluate.py --config ${CONFIG_PATH} ${CHECKPOINT_ARG}
EOF

echo "Job submitted successfully"
