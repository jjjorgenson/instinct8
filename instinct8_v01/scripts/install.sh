#!/bin/bash
# SFHM Installation Script

set -e

echo "Installing SFHM (Salience-First Hierarchical Memory)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
required_version="3.9"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.9+ required, found $python_version"
    exit 1
fi

echo "Python version: $python_version"

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install packages in order
echo "Installing sfhm-core..."
pip install -e sfhm-core

echo "Installing sfhm-py-backend..."
pip install -e sfhm-py

echo "Installing evaluation framework..."
pip install -e evaluation

echo "Installing root package..."
pip install -e .

# Check for Rust and optionally build sfhm-rs
if command -v cargo &> /dev/null; then
    echo ""
    read -p "Rust found. Build high-performance Rust backend? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Building Rust backend..."
        pip install maturin
        cd sfhm-rs
        maturin develop --release
        cd ..
        echo "Rust backend installed."
    fi
else
    echo ""
    echo "Note: Rust not found. Using Python backend (still fast!)."
    echo "To enable Rust backend later: install Rust, then run 'make build-rust'"
fi

echo ""
echo "Installation complete!"
echo ""
echo "Quick test:"
echo "  source venv/bin/activate"
echo "  python -c 'from sfhm import SFHMStrategy; print(\"SFHM ready!\")'"
echo ""
echo "Run evaluation:"
echo "  make eval-quick"
