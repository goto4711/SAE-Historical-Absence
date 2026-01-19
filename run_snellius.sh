#!/bin/bash
#SBATCH --job-name=sae_gender_gap
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G

# ==============================================================================
# SNELLIUS CONFIGURATION
# ==============================================================================

# Load official 2023 environment and modules
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1

# Navigate to project directory
cd $HOME/SAE-Historical-Absence

# Activate Virtual Environment
if [ -d "venv" ]; then
    source venv/bin/activate
    export PATH=$PWD/venv/bin:$PATH
else
    echo "ERROR: Virtual environment 'venv' not found."
    echo "Run 'sbatch install_snellius.sh' first."
    exit 1
fi

# Create logs directory
mkdir -p logs

echo "Starting SAE Pipeline on $(hostname)"
echo "GPU information:"
nvidia-smi

# ==============================================================================
# LAYER 3: vLLM SERVER SETUP (Reasoning)
# ==============================================================================
# We start vLLM in the background to serve the Reasoning Model
# Updated to Qwen-2.5 0.5B for testing efficiency
MODEL_NAME="Qwen/Qwen2.5-0.5B-Instruct"
VLLM_PORT=8000

# Check if vLLM is already running
if curl -s http://localhost:$VLLM_PORT/v1/models > /dev/null; then
    echo "vLLM Server already detected on port $VLLM_PORT. Skipping launch."
    VLLM_PID=""
else
    echo ">>> Starting vLLM Server with model: $MODEL_NAME"
    # Use --device mps is for Mac, but here we are on A100 so standard CUDA is used.
    # We limit GPU memory for vLLM if needed, though on 1x A100 it should be fine.
    vllm serve $MODEL_NAME --port $VLLM_PORT --gpu-memory-utilization 0.5 &
    VLLM_PID=$!

    # Health check to wait for vLLM to be ready
    echo "Waiting for vLLM to initialize..."
    MAX_RETRIES=30
    RETRY_COUNT=0
    while ! curl -s http://localhost:$VLLM_PORT/v1/models > /dev/null; do
        sleep 10
        RETRY_COUNT=$((RETRY_COUNT+1))
        if [ $RETRY_COUNT -ge $MAX_RETRIES ]; then
            echo "vLLM failed to start in time. Exiting."
            kill $VLLM_PID
            exit 1
        fi
    done
    echo "vLLM is ready!"
fi

# Point the reasoning analyzer to the local vLLM instance
export REASONING_MODEL_URL="http://localhost:$VLLM_PORT/v1/"
export REASONING_MODEL_NAME="qwen2.5:0.5b" # Map to the local model

# ==============================================================================
# EXECUTION PIPELINE
# ==============================================================================

echo ">>> Step 1: Setup Data"
python src/setup_historical.py

echo ">>> Step 2: Train SAE"
python src/train_sae_history.py

echo ">>> Step 3: Find Absence"
python src/find_absence.py

echo ">>> Step 4: Multi-Layer Analysis"
python src/logprob_analyzer.py
python src/reasoning_analyzer.py

echo ">>> Step 5: Unified Report & Visualization"
python src/unified_analysis.py
python src/multi_layer_viz.py

# ==============================================================================
# CLEANUP
# ==============================================================================
echo "Shutting down vLLM server..."
if [ ! -z "$VLLM_PID" ]; then
    kill $VLLM_PID
else
    echo "vLLM server was pre-existing. Leaving it running."
fi

echo "Job Complete. Results in experiments/gender_gaps_19th_century/"
