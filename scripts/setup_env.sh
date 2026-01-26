#!/bin/bash
# Setup script for the Student-Teacher Experiment Framework
# Creates a virtual environment and installs all dependencies
#
# Usage: ./scripts/setup_env.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_ROOT/.venv"

echo "=============================================="
echo "Setting up Student-Teacher Experiment Framework"
echo "=============================================="
echo "Project root: $PROJECT_ROOT"
echo "Virtual env:  $VENV_DIR"
echo ""

# Check if venv already exists
if [ -d "$VENV_DIR" ]; then
    # Prompt before deleting existing env to avoid accidental data loss.
    echo "Virtual environment already exists at $VENV_DIR"
    read -p "Do you want to recreate it? (y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing virtual environment..."
        rm -rf "$VENV_DIR"
    else
        echo "Keeping existing environment. Run 'source .venv/bin/activate' to use it."
        exit 0
    fi
fi

# Create virtual environment in the project root for reproducibility.
echo "Creating virtual environment..."
python3 -m venv "$VENV_DIR"

# Activate it
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch (CPU version for compatibility, change for GPU)
echo "Installing PyTorch..."
# Detect if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "CUDA detected, installing GPU version..."
    pip install torch --index-url https://download.pytorch.org/whl/cu121
else
    echo "No CUDA detected, installing CPU version..."
    # For macOS with Apple Silicon
    if [[ "$(uname -m)" == "arm64" ]]; then
        pip install torch
    else
        pip install torch --index-url https://download.pytorch.org/whl/cpu
    fi
fi

# Install the project and dependencies
echo "Installing project dependencies..."
pip install -e "$PROJECT_ROOT"

# Install additional dependencies for experiments
echo "Installing additional experiment dependencies..."
pip install anthropic pyyaml

# Verify installation
echo ""
echo "Verifying installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')

from assistant_axis import TraitSteerer
print('TraitSteerer import: OK')

from assistant_axis.experiments import run_experiment, evil_student_good_teacher
print('Experiments module import: OK')

print('\\n✓ All imports successful!')
"

echo ""
echo "=============================================="
echo "Setup complete!"
echo "=============================================="
echo ""
echo "To activate the environment:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "To run an experiment:"
echo "  ./scripts/run_experiment.sh"
echo ""
echo "To run the end-to-end test:"
echo "  ./scripts/run_e2e_test.sh"
echo ""
