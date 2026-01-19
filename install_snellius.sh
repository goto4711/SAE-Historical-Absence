#!/bin/bash
#SBATCH --job-name=sae_install
#SBATCH --output=logs/install_%j.out
#SBATCH --error=logs/install_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18

# Load modules
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1

# Navigate to project directory
cd $HOME/SAE-Historical-Absence

echo "Creating virtual environment..."
python -m venv venv
source venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing core dependencies..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets pandas scipy matplotlib seaborn dspy-ai python-dotenv

echo "Installing vLLM..."
pip install vllm

echo "Installation complete. Virtual environment ready in 'venv' folder."
