#!/bin/bash

# Build script for creating executable with PyInstaller

echo "=========================================="
echo "Building Image Indexing App Executable"
echo "=========================================="

# Check if PyInstaller is installed
if ! command -v pyinstaller &> /dev/null; then
    echo "PyInstaller not found. Installing..."
    pip install pyinstaller
fi

# Check Python version
echo "Python version:"
python --version

# Clean previous builds thoroughly
echo ""
echo "Cleaning previous builds..."
rm -rf build/
rm -rf dist/
# Also clean PyInstaller cache
rm -rf __pycache__/
find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true

# Create necessary directories
mkdir -p .indexes/scene_embedding_store
mkdir -p .data

# Check if model files exist
if [ ! -f "yolov8n.pt" ]; then
    echo "Warning: yolov8n.pt not found. The app will download it on first run."
fi

# Build the executable
echo ""
echo "Building executable (this may take 10-20 minutes)..."

# Try building - if it fails due to symlink issues, clean and retry
if ! pyinstaller image_indexing_app.spec --noconfirm --clean; then
    echo ""
    echo "Build failed. Cleaning symlinks and retrying..."
    # Remove problematic symlinks in dist if they exist
    if [ -d "dist/ImageIndexingApp" ]; then
        find dist/ImageIndexingApp -type l -delete 2>/dev/null || true
        # Remove specific problematic framework Resources symlinks
        find dist/ImageIndexingApp -path "*/PyQt6/Qt6/lib/*.framework/Resources" -type l -delete 2>/dev/null || true
    fi
    # Clean and retry
    rm -rf build/ dist/
    pyinstaller image_indexing_app.spec --noconfirm --clean
fi

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Build successful!"
    echo "=========================================="
    echo "Executable location: dist/ImageIndexingApp/ImageIndexingApp"
    echo ""
    echo "To test the executable:"
    echo "  cd dist/ImageIndexingApp"
    echo "  ./ImageIndexingApp"
    echo ""
    echo "To distribute:"
    echo "  Copy the entire 'dist/ImageIndexingApp' folder to the target machine"
    echo "  Make sure the target machine has the same OS (macOS/Linux/Windows)"
else
    echo ""
    echo "=========================================="
    echo "Build failed! Check the error messages above."
    echo "=========================================="
    exit 1
fi
