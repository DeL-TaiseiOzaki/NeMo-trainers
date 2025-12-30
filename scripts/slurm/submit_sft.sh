#!/bin/bash
# Submit SFT training job to Slurm
set -euo pipefail

CONFIG_PATH=${1:?"Usage: $0 <config_path> [job_name] [num_nodes] [gpus_per_node] [backend]"}
JOB_NAME=${2:-"sft-training"}
NUM_NODES=${3:-1}
GPUS_PER_NODE=${4:-8}
BACKEND=${5:-"nemo_rl"}

echo "Submitting SFT job..."
echo "Config: ${CONFIG_PATH}"
echo "Backend: ${BACKEND}"
echo "Nodes: ${NUM_NODES}, GPUs/node: ${GPUS_PER_NODE}"

sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=${NUM_NODES}
#SBATCH --ntasks-per-node=${GPUS_PER_NODE}
#SBATCH --gpus-per-node=${GPUS_PER_NODE}
#SBATCH --time=24:00:00
#SBATCH --output=outputs/logs/${JOB_NAME}-%j.out
#SBATCH --error=outputs/logs/${JOB_NAME}-%j.err

# Load base environment
source scripts/slurm/templates/base_slurm.sh

# Run training
uv run src/nemo_trainers/sft.py --config ${CONFIG_PATH} --backend ${BACKEND}
EOF

echo "Job submitted successfully"
