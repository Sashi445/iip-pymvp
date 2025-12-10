# PyInstaller hook for ultralytics
# This prevents PyInstaller from recursively analyzing all ultralytics submodules

from PyInstaller.utils.hooks import collect_data_files

# Only collect essential data files
datas = collect_data_files('ultralytics', includes=['*.yaml', '*.yml'])

# Don't collect all submodules
hiddenimports = []
