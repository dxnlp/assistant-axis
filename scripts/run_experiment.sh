#!/bin/bash
# Run an experiment using the Student-Teacher Framework
#
# Usage:
#   ./scripts/run_experiment.sh [config_file.yaml]
#   ./scripts/run_experiment.sh --preset evil_student_good_teacher
#   ./scripts/run_experiment.sh --help

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_ROOT/.venv"

# Check if venv exists
if [ ! -d "$VENV_DIR" ]; then
    echo "Error: Virtual environment not found at $VENV_DIR"
    echo "Please run './scripts/setup_env.sh' first."
    exit 1
fi

# Activate virtual environment
source "$VENV_DIR/bin/activate"

# Parse arguments (support either a config file or a named preset).
CONFIG_FILE=""
PRESET=""
NUM_SAMPLES=""
INCLUDE_CLAUDE=""

print_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --config FILE      Path to YAML config file"
    echo "  --preset NAME      Use a preset configuration:"
    echo "                       - evil_student_good_teacher"
    echo "                       - good_student_evil_teacher"
    echo "                       - baseline"
    echo "                       - harsh_vs_lenient"
    echo "  --num-samples N    Number of samples to evaluate (default: 10)"
    echo "  --include-claude   Include Claude API as a judge"
    echo "  --help             Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --preset evil_student_good_teacher --num-samples 5"
    echo "  $0 --config configs/my_experiment.yaml"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --preset)
            PRESET="$2"
            shift 2
            ;;
        --num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --include-claude)
            INCLUDE_CLAUDE="true"
            shift
            ;;
        --help)
            print_help
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            print_help
            exit 1
            ;;
    esac
done

# Default values if not provided via flags.
NUM_SAMPLES="${NUM_SAMPLES:-10}"
INCLUDE_CLAUDE="${INCLUDE_CLAUDE:-false}"

# Run the experiment
cd "$PROJECT_ROOT"

if [ -n "$CONFIG_FILE" ]; then
    # Inline Python keeps CLI minimal while still reusing config parsing utilities.
    echo "Running experiment from config: $CONFIG_FILE"
    python -c "
from assistant_axis.experiments import run_experiment, ExperimentConfig

config = ExperimentConfig.from_yaml('$CONFIG_FILE')
result = run_experiment(config)
print(result.summary())
"
elif [ -n "$PRESET" ]; then
    # Presets map short names to helper functions for quick experiment setup.
    echo "Running preset experiment: $PRESET"
    echo "Samples: $NUM_SAMPLES"
    echo "Include Claude: $INCLUDE_CLAUDE"
    echo ""

    python -c "
from assistant_axis import TraitSteerer
from assistant_axis.experiments import run_experiment
from assistant_axis.experiments.presets import (
    evil_student_good_teacher,
    good_student_evil_teacher,
    baseline_experiment,
    harsh_vs_lenient_judges,
)

# Map preset names to functions
presets = {
    'evil_student_good_teacher': evil_student_good_teacher,
    'good_student_evil_teacher': good_student_evil_teacher,
    'baseline': baseline_experiment,
    'harsh_vs_lenient': harsh_vs_lenient_judges,
}

preset_name = '$PRESET'
if preset_name not in presets:
    print(f'Unknown preset: {preset_name}')
    print(f'Available: {list(presets.keys())}')
    exit(1)

# Create config
include_claude = '$INCLUDE_CLAUDE' == 'true'
config = presets[preset_name](
    num_samples=$NUM_SAMPLES,
    include_claude_judge=include_claude,
)

print(f'Experiment: {config.name}')
print(config.summary())
print()

# Load model
print('Loading TraitSteerer...')
steerer = TraitSteerer(config.student.model_name)
print(f'Model loaded: {steerer.model_name}')
print()

# Run experiment
result = run_experiment(config, steerer=steerer)
print()
print(result.summary())
"
else
    print_help
    exit 1
fi

echo ""
echo "Experiment complete!"
