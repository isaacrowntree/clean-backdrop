# Clean Backdrop

Free, open-source tool to clean up studio photo backdrops. Uses shadow lifting and frequency separation to remove shadows, marks, and blemishes while preserving the subject perfectly. No AI inpainting artifacts - just clean math on your GPU.

An alternative to paid tools like Retouch4me Clean Backdrop.

### Before & After

| Before | After |
|--------|-------|
| ![Before](docs/before.jpg) | ![After](docs/after.jpg) |

## How It Works

Two complementary techniques:

1. **Shadow Lift** - Blends cast shadows toward the sampled clean wall color. Removes shadows while preserving the natural wall gradient. Adjustable strength 0-100%.

2. **Texture Smoothing** (Frequency Separation) - Separates the image into low-frequency (lighting gradient) and high-frequency (texture/marks/scuffs). Smooths the texture while keeping the gradient intact. No false positives, no smudging.

Both techniques use **birefnet-portrait** for subject segmentation (state-of-the-art edge quality) and run on GPU via CUDA.

### Smart Edge Handling

- **Smooth subject masking** - Distance-based feathering that scales with image size, eliminating hard "bar" artifacts at subject boundaries. No visible seams between processed background and subject.
- **Automatic floor detection** - Distinguishes real floors (wood, tile) from wall shadow/vignetting using color analysis. Real floors are preserved; shadow darkening on walls is cleaned.
- **Vertical floor transition** - Wall-to-floor boundary uses a row-based ramp so floor texture and contact shadows around feet are never disturbed.

## Web UI

Local web interface with sliders and instant preview.

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:5000
```

- Drop images from Explorer or paste a file path
- Adjust shadow lift and texture smoothing independently
- View tabs: Original | Shadows | Texture | Preview
- Auto-processes on image load
- Save outputs next to the original with `_clean` suffix
- ICC color profiles and EXIF metadata preserved

## Batch Processing

```bash
# Shadow lift + texture smoothing
python batch.py "D:\Photos\Export\My Shoot" --lift 70 --texture 50

# Shadow lift only
python batch.py /path/to/folder --lift 80 --texture 0

# Custom output folder
python batch.py "D:\Photos\shoot" --output retouched --lift 100 --texture 60

# Disable floor detection (treat everything as wall)
python batch.py /path/to/folder --no-floor
```

## Command line and tool contract

Installed as a package (see Installation), clean-backdrop is one command, `clean-backdrop`, with the
web UI and the batch script as subcommands and the [tool contract](https://github.com/isaacrowntree/siftshot/blob/main/docs/tools/contract.md)
that lets front ends such as Siftshot (and agents) drive it:

```bash
clean-backdrop describe --json                  # what it takes, its parameters, presets, hardware here
clean-backdrop run --json photo.jpg more/*.jpg  # JSON lines on stdout; outputs are photo_clean.jpg etc.
clean-backdrop run --json --params p.json --out cleaned/ shoot/*.tif
clean-backdrop run --json --preview photo.jpg   # small JPEG (long edge 1600) in a temp folder, for before/after
clean-backdrop prepare --json                   # download the model (~973 MB) with progress, ahead of time
clean-backdrop web                              # the web UI (same as python app.py)
clean-backdrop batch "D:\Photos\shoot" --lift 80   # the batch script (same as python batch.py)
```

- **Parameters** (`--params`, a JSON object; missing keys take their defaults): `lift` 0–100 (70),
  `texture` 0–100 (50), `floor` true/false (true; false is batch.py's `--no-floor`). Presets: Default,
  Shadows only, Strong, Seamless paper.
- **Outputs never replace anything**: `<name>_clean.<ext>` next to the input (or in `--out`), and
  `<name>_clean (2).<ext>` if that exists. Each is written to a temporary file and renamed when complete.
- **Metadata**: EXIF, the ICC profile and the input's XMP are copied; `xmp:CreatorTool` is set to
  `clean-backdrop <version>` and `siftshot:Tool` records the parameters.
- **Events** (stdout, one JSON object per line): `start`, `progress` (stages reading, downloading,
  segmenting, cleaning, writing), `result` (input, output, ms, device), `error` (input, message, code), `end`.
- **Exit codes**: 0 all done, 1 some failed, 2 bad arguments or parameters, 3 can't run here (no usable
  device, or the model can't be downloaded), 130 cancelled. SIGINT/SIGTERM (Ctrl-Break on Windows) stop
  it after or during the current photo, leaving nothing partial.
- Repeated previews of the same photo skip segmentation: its mask is cached (lossless) under the user cache
  folder (`clean-backdrop/masks`, newest 200).

The results are the same pixels as before packaging: `tests/test_regression.py` compares the CLI, the batch
script and the maths bit for bit with the code as it was (`tests/legacy_reference.py`), on synthetic studio
images and a public-domain portrait.

### Apple silicon

Runs on a Mac with the standard `onnxruntime` package; segmentation uses the CPU, picked automatically
(`describe` shows `"available": ["cpu"]`). Measured on Apple silicon with ONNX Runtime 1.32: the CPU takes
about 10 s a photo; ONNX Runtime's Core ML provider is not usable for birefnet-portrait (its ML Program
format fails to compile the model after about 15 minutes; the NeuralNetwork format compiles in about a minute
but runs 3–40 times slower than the CPU, with masks within 4 levels of the CPU's). `CLEAN_BACKDROP_DEVICE=coreml`
tries it anyway. Output on a Mac is bit-identical to the CPU path anywhere else with the same packages.

### NVIDIA

`uv tool install "clean-backdrop[cuda] @ git+https://github.com/isaacrowntree/clean-backdrop"` brings CUDA
and cuDNN from PyPI (no system cuDNN setup); without the extra, a system CUDA/cuDNN is used if present, else
the CPU. `CLEAN_BACKDROP_DEVICE=cuda|cpu` forces a device.

### The two pipelines in this repository

`app.py`, `batch.py`, `/clean` and the CLI all run one pipeline: shadow lift + frequency separation around a
birefnet-portrait mask (`clean_backdrop/core.py`). `clean_backdrop_lama.py` is the earlier LaMa / Stable
Diffusion inpainting version (formerly `clean_backdrop.py`), kept for reference only: nothing uses it and its
dependencies (torch, diffusers) aren't installed by the package.

## Requirements

- Python 3.11–3.13
- NVIDIA GPU with CUDA (fastest), or any Mac/PC on the CPU
- cuDNN 9 (for GPU-accelerated segmentation via `onnxruntime-gpu`)
- ~928MB for birefnet-portrait model (downloaded on first run)

## Installation

As a command (brings its own Python; `uv` from https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/isaacrowntree/clean-backdrop
clean-backdrop prepare   # optional: download the model now
```

Or from a checkout, for the web UI and batch script as before:

```bash
git clone https://github.com/isaacrowntree/clean-backdrop.git
cd clean-backdrop
pip install -e .          # or: pip install -r requirements.txt
pip install onnxruntime-gpu  # for GPU segmentation
```

Tests: `pip install -e ".[test]" && pytest` (the model-dependent ones run when the model is downloaded).

### cuDNN Setup

ONNX Runtime needs `libcudnn.so.9` on `LD_LIBRARY_PATH`. If you see a `libcudnn.so.9: cannot open shared object file` error, find and export the path:

```bash
# Find cuDNN on your system
find /usr -name "libcudnn.so.9" 2>/dev/null
find /usr/local -name "libcudnn.so.9" 2>/dev/null

# Add to your shell profile (adjust path to match your system)
echo 'export LD_LIBRARY_PATH="/path/to/cudnn/lib:$LD_LIBRARY_PATH"' >> ~/.bashrc
source ~/.bashrc
```

Without cuDNN, segmentation falls back to CPU (slower but still works).

## License

MIT License - see [LICENSE](LICENSE) for details.
