#!/bin/bash
# SafeVLA environment setup (uv-based)
set -e

# Set HF_HOME before running this script to keep model downloads on a large disk.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"

echo "=== SafeVLA Environment Setup ==="
echo "HF_HOME=$HF_HOME"

# Install uv if not present
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Sync project dependencies (creates .venv automatically)
uv sync

# LIBERO requires editable install due to broken package structure
LIBERO_DIR="${LIBERO_DIR:-$(dirname "$(pwd)")/LIBERO}"
if [ ! -d "$LIBERO_DIR" ]; then
    echo "Cloning LIBERO to $LIBERO_DIR ..."
    git clone --depth=1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
    touch "$LIBERO_DIR/libero/__init__.py"  # fix missing init
fi
uv pip install --python .venv/bin/python --no-deps -e "$LIBERO_DIR"

# Initialize LIBERO config if needed
if [ ! -f "$HOME/.libero/config.yaml" ]; then
    uv run python -c "
import yaml, os
libero_root = '$LIBERO_DIR/libero/libero'
config = {
    'benchmark_root': libero_root,
    'bddl_files': os.path.join(libero_root, 'bddl_files'),
    'init_states': os.path.join(libero_root, 'init_files'),
    'datasets': '$LIBERO_DIR/datasets',
    'assets': os.path.join(libero_root, 'assets'),
}
os.makedirs('$LIBERO_DIR/datasets', exist_ok=True)
os.makedirs(os.path.expanduser('~/.libero'), exist_ok=True)
with open(os.path.expanduser('~/.libero/config.yaml'), 'w') as f:
    yaml.dump(config, f)
print('LIBERO config initialized')
"
fi

echo "=== Setup complete ==="
echo "Run commands with: uv run python ..."
echo "Or activate venv: source .venv/bin/activate"
