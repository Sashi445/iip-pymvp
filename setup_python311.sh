#!/bin/bash

# Script to set up Python 3.11 and recreate virtual environment

echo "=========================================="
echo "Setting up Python 3.11 for Image Indexing App"
echo "=========================================="

cd /Users/sashi/Desktop/image-indexing-project/knowledge_graph_test/image_indexing_app

# Step 1: Check if Python 3.11 is installed
echo "Checking for Python 3.11..."
if pyenv versions | grep -q "3.11"; then
    echo "✓ Python 3.11 is already installed"
    PYTHON_VERSION=$(pyenv versions | grep "3.11" | tail -1 | awk '{print $1}' | tr -d '*')
    echo "  Found version: $PYTHON_VERSION"
else
    echo "Python 3.11 not found. Installing..."
    echo "This may take 10-15 minutes..."
    pyenv install 3.11.9
    if [ $? -ne 0 ]; then
        echo "Failed to install Python 3.11.9, trying 3.11.0..."
        pyenv install 3.11.0
    fi
    PYTHON_VERSION="3.11.9"
fi

# Step 2: Set Python 3.11 for this project
echo ""
echo "Setting Python 3.11 for this project..."
pyenv local $PYTHON_VERSION

# Step 3: Verify Python version
echo ""
echo "Verifying Python version..."
python --version

# Step 4: Remove old virtual environment
echo ""
echo "Removing old virtual environment..."
rm -rf .venv

# Step 5: Create new virtual environment with Python 3.11
echo ""
echo "Creating new virtual environment with Python 3.11..."
uv venv --python 3.11

# Step 6: Activate the environment
echo ""
echo "Activating virtual environment..."
source .venv/bin/activate

# Step 7: Verify activation
echo ""
echo "Verifying activation..."
if [ -n "$VIRTUAL_ENV" ]; then
    echo "✓ Virtual environment activated: $VIRTUAL_ENV"
    python --version
    which python
else
    echo "✗ Virtual environment not activated"
    echo "Try running: source .venv/bin/activate"
fi

# Step 8: Install dependencies
echo ""
echo "Installing dependencies..."
uv pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To activate the environment in the future:"
echo "  source .venv/bin/activate"
echo ""
echo "Or use uv run (no activation needed):"
echo "  uv run python main.py"
echo ""
