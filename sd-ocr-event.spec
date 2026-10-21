import os

import rapidocr

from PyInstaller.utils.hooks import collect_all

# ---------------------------------------------------------
# Collect RapidOCR
# ---------------------------------------------------------

rapidocr_datas, rapidocr_binaries, rapidocr_hiddenimports = collect_all("rapidocr")

# ---------------------------------------------------------
# Collect OpenVINO
# ---------------------------------------------------------

openvino_datas, openvino_binaries, openvino_hiddenimports = collect_all("openvino")

# ---------------------------------------------------------
# Merge package data
# ---------------------------------------------------------

torch_datas, torch_binaries, torch_hidden = collect_all("torch")
transformers_datas, transformers_binaries, transformers_hidden = collect_all("transformers")
shapely_datas, shapely_binaries, shapely_hiddenimports = collect_all("shapely")
onnx_datas, onnx_binaries, onnx_hidden = collect_all("onnxruntime")

datas = [("models/Qwen3-0.6B", "models/Qwen3-0.6B"),]
datas.extend(rapidocr_datas)
datas.extend(shapely_datas)
datas.extend(openvino_datas)
datas.extend(torch_datas)
datas.extend(transformers_datas)
datas.extend(onnx_datas)

binaries = []
binaries.extend(rapidocr_binaries)
binaries.extend(shapely_binaries)
binaries.extend(openvino_binaries)
binaries.extend(torch_binaries)
binaries.extend(transformers_binaries)
binaries.extend(onnx_binaries)


hiddenimports = []
hiddenimports.extend(rapidocr_hiddenimports)
hiddenimports.extend(shapely_hiddenimports)
hiddenimports.extend(openvino_hiddenimports)
hiddenimports.extend(torch_hidden)
hiddenimports.extend(transformers_hidden)
hiddenimports.extend(onnx_hidden)


# ---------------------------------------------------------
# Analysis
# ---------------------------------------------------------

block_cipher = None

a = Analysis(
    ["sd_ocr_event/__main__.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
)

# ---------------------------------------------------------
# PYZ
# ---------------------------------------------------------

pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=block_cipher,
)


# ---------------------------------------------------------
# EXE
# ---------------------------------------------------------

exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="sd-ocr-event",
    debug=False,
    strip=False,
    upx=False,
    console=True,
    contents_directory=".",
    upx_exclude=[
        '_uuid.pyd',
        'vcruntime140.dll',
        'ucrtbase.dll',
        'python3.dll',
        'python311.dll',
    ],
)

# ---------------------------------------------------------
# COLLECT
# ---------------------------------------------------------

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="sd-ocr-event",
)