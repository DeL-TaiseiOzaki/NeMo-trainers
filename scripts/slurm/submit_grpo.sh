#!/bin/bash
# Submit GRPO training job to Slurm
set -euo pipefail

CONFIG_PATH=${1:?"Usage: $0 <config_path> [job_name] [num_nodes] [gpus_per_node]"}
JOB_NAME=${2:-"grpo-training"}
NUM_NODES=${3:-1}
GPUS_PER_NODE=${4:-8}

# Calculate total tasks
NTASKS=$((NUM_NODES * GPUS_PER_NODE))

echo "Submitting GRPO job..."
echo "Config: ${CONFIG_PATH}"
echo "Nodes: ${NUM_NODES}, GPUs/node: ${GPUS_PER_NODE}"

sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=${NUM_NODES}
#SBATCH --ntasks-per-node=${GPUS_PER_NODE}
#SBATCH --gpus-per-node=${GPUS_PER_NODE}
#SBATCH --time=48:00:00
#SBATCH --output=outputs/logs/${JOB_NAME}-%j.out
#SBATCH --error=outputs/logs/${JOB_NAME}-%j.err

# Load base environment
source scripts/slurm/templates/base_slurm.sh

# Run training
uv run src/nemo_trainers/grpo.py --config ${CONFIG_PATH}
EOF

echo "Job submitted successfully"
