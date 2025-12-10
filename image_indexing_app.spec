# -*- mode: python ; coding: utf-8 -*-

import sys
from PyInstaller.utils.hooks import collect_data_files
import os

block_cipher = None

# Collect all data files for transformers, torch, etc.
datas = []

# Add model files
datas += [
    ('yolov8n.pt', '.'),
    ('.indexes/scene_embedding_store/places365_labels.txt', '.indexes/scene_embedding_store/'),
    ('.indexes/scene_embedding_store/resnet50_places365.pth.tar', '.indexes/scene_embedding_store/'),
]

# Collect data files - be conservative to avoid recursion issues
# PyInstaller will auto-detect most dependencies, so we only add essential ones

# Hidden imports - modules that PyInstaller might miss
hiddenimports = [
    # Standard library modules needed by various packages
    'email',
    'email.mime',
    'email.mime.text',
    'email.mime.multipart',
    'unittest',
    'unittest.mock',
    'http',
    'http.client',
    'http.server',
    'pkg_resources',
    'pkg_resources.py2_warn',
    # PyTorch modules - include all to avoid missing dependencies
    'torch',
    'torch.distributed',
    'torch.distributed.rpc',
    'torch.multiprocessing',
    'torch.utils',
    'torch.utils.data',
    'torch.utils.data.dataloader',
    'torch.utils.bottleneck',
    'torch.autograd',
    'torch.autograd.gradcheck',
    'torch.testing',
    'torch.testing._internal',
    'torch.nested',
    'torch.fx',
    'torch._logging',
    'torch._guards',
    'torchvision',
    # Ultralytics modules
    'ultralytics',
    'ultralytics.models',
    'ultralytics.utils',
    'ultralytics.cfg',
    # Application modules
    'core.faiss_stores',
    'core.face_indexer',
    'core.scene_indexer',
    'core.object_indexer',
    'core.knowledge_graph',
    'core.metadata_indexer',
    'core.state',
    'data.database',
    'data.models',
    'gui',
    'gui.components',
    'gui.windows',
]

# Don't use collect_submodules - it causes recursion issues
# Instead, manually add critical submodules
try:
    import transformers
    hiddenimports.append('transformers.models')
    hiddenimports.append('transformers.tokenization_utils')
    hiddenimports.append('transformers.configuration_utils')
except:
    pass

try:
    import ultralytics
    hiddenimports.append('ultralytics.models')
    hiddenimports.append('ultralytics.utils')
    hiddenimports.append('ultralytics.cfg')
except:
    pass

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],  # Don't use custom hooks to avoid issues
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Only exclude test modules and truly unnecessary packages
        'matplotlib.tests',
        'numpy.tests',
        'pandas.tests',
        'IPython',
        'jupyter',
        'notebook',
        'pytest',
        'setuptools.tests',
        'distutils',
        'tkinter',
        'urllib3.packages',
        'urllib3.contrib',
        # Only exclude non-essential transformers modules
        'transformers.commands',
        'transformers.testing_utils',
        'transformers.benchmark',
        # Only exclude non-essential ultralytics modules
        # (none excluded now)
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ImageIndexingApp',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='ImageIndexingApp',
)
