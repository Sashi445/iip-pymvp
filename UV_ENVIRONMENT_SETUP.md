# Setting Up Virtual Environment with uv

## The Issue

With `uv`, the virtual environment activation works slightly differently than standard `venv`.

## Solution: Create and Activate Environment

### Step 1: Create the virtual environment

```bash
cd /Users/sashi/Desktop/image-indexing-project/knowledge_graph_test/image_indexing_app

# Create venv with Python 3.11
uv venv --python 3.11

# Or if Python 3.11 is already your default:
uv venv
```

### Step 2: Activate the environment

**For macOS/Linux (zsh/bash):**

```bash
source .venv/bin/activate
```

**If that doesn't work, try:**

```bash
. .venv/bin/activate
```

**Or use uv's built-in activation:**

```bash
# uv can activate automatically when you use uv run
uv run python main.py
```

### Step 3: Verify activation

After activation, you should see `(.venv)` in your prompt:

```bash
(.venv) user@machine:~/image_indexing_app$
```

Check Python version:

```bash
python --version  # Should show 3.11.x
which python      # Should point to .venv/bin/python
```

### Step 4: Install dependencies

**Option A: Using uv (recommended):**

```bash
uv pip install -r requirements.txt
```

**Option B: Using uv sync (if you have pyproject.toml):**

```bash
uv sync
```

## Alternative: Use uv run (No activation needed)

You can also use `uv` without activating the environment:

```bash
# Run commands directly with uv
uv run python main.py

# Install packages
uv pip install package_name

# Run scripts
uv run python script.py
```

## Troubleshooting

### If `.venv/bin/activate` doesn't exist:

1. **Check if venv was created:**

   ```bash
   ls -la .venv/
   ```

2. **Recreate the venv:**
   ```bash
   rm -rf .venv
   uv venv --python 3.11
   ```

### If activation doesn't work:

**Try explicit path:**

```bash
source /Users/sashi/Desktop/image-indexing-project/knowledge_graph_test/image_indexing_app/.venv/bin/activate
```

**Or use uv run instead:**

```bash
# No activation needed!
uv run python main.py
```

### If Python 3.11 is not found:

```bash
# Check available Python versions
pyenv versions

# Install Python 3.11 if needed
pyenv install 3.11.9

# Set it for this project
pyenv local 3.11.9

# Then create venv
uv venv --python 3.11
```

## Quick Setup Script

Run this to set everything up:

```bash
cd /Users/sashi/Desktop/image-indexing-project/knowledge_graph_test/image_indexing_app

# Remove old venv if exists
rm -rf .venv

# Create new venv with Python 3.11
uv venv --python 3.11

# Activate
source .venv/bin/activate

# Verify
python --version

# Install dependencies
uv pip install -r requirements.txt
```
