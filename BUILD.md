# Building the Executable

## Quick Start

```bash
./build.sh
```

## Prerequisites

1. **Python 3.11** installed and active
2. **PyInstaller** installed (will be installed automatically if missing)
3. All dependencies installed in virtual environment

## Build Process

The build script will:

1. Check/install PyInstaller
2. Clean previous builds
3. Build the executable using `image_indexing_app.spec`
4. Create output in `dist/ImageIndexingApp/`

## Output

After building, you'll find:

- **Location:** `dist/ImageIndexingApp/ImageIndexingApp`
- **Type:** Directory-based build (onedir mode)
- **Size:** ~1-3 GB (includes all dependencies)

## Testing

```bash
cd dist/ImageIndexingApp
./ImageIndexingApp
```

## Distribution

Copy the entire `dist/ImageIndexingApp` folder to the target machine. The target machine must:

- Have the same OS (macOS/Linux/Windows)
- Not require Python installation
- Have 4GB+ RAM and 5GB+ free disk space

## Troubleshooting

### Build fails with import errors

- Make sure all dependencies are installed: `uv pip install -r requirements.txt`
- Check that Python 3.11 is active: `python --version`

### Executable doesn't run

- Enable console in spec file: Change `console=False` to `console=True`
- Check error messages in console
- Verify model files are included

### File size is very large

- This is normal! The executable includes PyTorch, PyQt6, and all ML models
- Consider using `--onedir` mode (already enabled) to reduce single-file size
