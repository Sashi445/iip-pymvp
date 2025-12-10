# PyInstaller hook for transformers
# This prevents PyInstaller from recursively analyzing all transformers submodules

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# Only collect essential data files, not all submodules
datas = collect_data_files('transformers', includes=['*.json', '*.txt'])

# Don't collect all submodules - let PyInstaller auto-detect what's needed
hiddenimports = []
