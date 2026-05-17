<h1 align="center">Bird Species Identifier</h1>

<p align="center">
  Upload a photo of a bird, get the species, and listen to its real-world call —
  all from a single desktop app.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/dataset-CUB--200--2011-success" alt="CUB-200-2011">
  <img src="https://img.shields.io/badge/accuracy-84.57%25-brightgreen" alt="Accuracy 84.57%">
</p>

<p align="center">
  <img src="docs/screenshots/classified_dark.png" alt="Main window" width="85%">
</p>

---

## What it does

A two-stage pipeline wrapped in a Tkinter GUI:

1. **Vision** — a CNN classifies the uploaded image into one of 200 bird species
   from the CUB-200-2011 dataset.
2. **Audio** — the top predictions become clickable. One click fetches that
   species' recording from [xeno-canto](https://xeno-canto.org) (the world's
   largest bird-sound archive), caches it locally, and plays it back.

The model returns top-5 predictions, so even when the top-1 is wrong the
correct bird is almost always one button away (top-5 accuracy is 96.25%).

## Features

- 200-class fine-grained bird image classification
- Top-5 ranking with per-class confidence bars
- One-click audio playback of any predicted species via xeno-canto
- Disk cache for recordings (no re-download on repeat plays)
- Modern desktop GUI (CustomTkinter) with **dark / light theme toggle**
- GPU inference when CUDA is available, CPU fallback otherwise
- Checkpoint format embeds class names and architecture metadata, so the GUI
  auto-rebuilds the right model for any supported backbone

## Screenshots

<table>
  <tr>
    <td align="center">
      <img src="docs/screenshots/main_dark.png" width="100%"><br>
      <sub><b>1. Startup</b> — load a checkpoint, then an image.</sub>
    </td>
    <td align="center">
      <img src="docs/screenshots/classified_dark.png" width="100%"><br>
      <sub><b>2. Classified</b> — top-1 highlighted, top-2..5 listed.</sub>
    </td>
    <td align="center">
      <img src="docs/screenshots/playing_dark.png" width="100%"><br>
      <sub><b>3. Playing audio</b> — call fetched from xeno-canto.</sub>
    </td>
  </tr>
</table>

The interface ships with a built-in theme toggle (top-right): both **dark**
and **light** themes are first-class.

<p align="center">
  <img src="docs/screenshots/classified_light.png" alt="Light theme" width="85%"><br>
  <sub>Same view in light theme — flip the segmented control to switch.</sub>
</p>

## How it works

```
                  +---------+        +------------------+
   bird photo --->|  CNN    |--------|  top-5 species   |
                  +---------+        +---------+--------+
                                               |
                                               | user clicks Play
                                               v
                                     +-----------------------+
                                     | xeno-canto API search |
                                     +-----------+-----------+
                                                 |
                                                 v
                                     +-----------------------+
                                     | download mp3 (cached) |
                                     +-----------+-----------+
                                                 |
                                                 v
                                     +-----------------------+
                                     |   pygame.mixer play   |
                                     +-----------------------+
```

### Model architecture

<p align="center">
  <img src="docs/architecture.png" alt="Network architecture" width="55%">
</p>

The network is an **EfficientNet-V2-S** backbone (Tan & Le, ICML 2021)
pretrained on ImageNet-1k, with the 1000-class classifier head replaced by a
small CUB-specific head.

**Per-stage breakdown** (channels and resolutions for a 224×224 input):

| # | Stage | Operator | Stride | Channels | Repeats |
|---|---|---|---|---|---|
| 0 | Stem | Conv 3×3 + BN + SiLU | 2 | 24 | 1 |
| 1 | Block 1 | Fused-MBConv (expand 1) | 1 | 24 | 2 |
| 2 | Block 2 | Fused-MBConv (expand 4) | 2 | 48 | 4 |
| 3 | Block 3 | Fused-MBConv (expand 4) | 2 | 64 | 4 |
| 4 | Block 4 | MBConv + SE (expand 4) | 2 | 128 | 6 |
| 5 | Block 5 | MBConv + SE (expand 6) | 1 | 160 | 9 |
| 6 | Block 6 | MBConv + SE (expand 6) | 2 | 256 | 15 |
| 7 | Head conv | Conv 1×1 + BN + SiLU | 1 | 1280 | 1 |
| 8 | Pooling | Global Average Pool | — | 1280 | — |
| 9 | **Classifier head** | **Dropout(0.3) → Linear(1280 → 200)** | — | 200 | — |

The early stages (1–3) use **Fused-MBConv** blocks — a single 3×3 conv
replaces the usual depthwise-separable pair, which is faster on early
high-resolution feature maps. Later stages (4–6) use standard **MBConv**
blocks with squeeze-and-excitation (SE) for channel attention.

**Training recipe:**

| Property | Value |
|---|---|
| Parameters | ≈21 M total (≈20 M backbone, ≈250 k head) |
| Input | 224×224 RGB, ImageNet normalization |
| Loss | Cross-entropy with label smoothing 0.1 |
| Optimizer | AdamW, weight decay `1e-4` |
| Learning rates | Backbone `1e-4`, head `1e-3` (discriminative) |
| Schedule | Cosine annealing over 30 epochs |
| Mixed precision | Yes (`torch.amp`) |
| Augmentation | RandomResizedCrop, HFlip, Rotation, ColorJitter, RandomErasing |

The backbone factory in [birdclassifier/network.py](birdclassifier/network.py)
also supports `efficientnet_b0`, `efficientnet_b3`, `resnet50`, and
`convnext_tiny` — the checkpoint stores the architecture name so the GUI
auto-rebuilds the right model with no manual configuration.

### Dataset

**CUB-200-2011** (Caltech-UCSD Birds-200-2011) — the standard fine-grained
bird classification benchmark.

| Stat | Value |
|---|---|
| Classes | 200 species |
| Images | 11,788 total |
| Train split | 5,994 images |
| Test split  | 5,794 images |
| Avg per class | ≈30 train images |
| Source | [vision.caltech.edu/visipedia](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) |

The dataset is fine-grained: many classes look nearly identical (e.g. *Brewer's
Blackbird* vs *Rusty Blackbird*), which is why audio playback is such a useful
disambiguator at inference time.

### Audio source

[xeno-canto](https://xeno-canto.org) — a community-driven archive with over
700,000 bird recordings. The app queries the v3 API
(`https://xeno-canto.org/api/3/recordings?query=<species>&key=<api_key>`),
sorts results by their A–E quality grade, and plays the highest-rated
recording. Recordings are cached under `~/.cache/birdclassifier/audio/`.

> **API key required.** Since 2024 the xeno-canto v3 API requires a free
> personal key — see [Setup → API key](#api-key-xeno-canto) below.

> **Attribution**: xeno-canto recordings are Creative Commons licensed.
> The recording ID and quality grade are visible in the status bar
> while playing.

## Results

Trained for 30 epochs on a single Kaggle T4 GPU.

| Metric | Score |
|---|---|
| Top-1 accuracy | **84.57%** |
| Top-5 accuracy | **96.25%** |
| Macro F1 | 0.8452 |
| Weighted F1 | 0.8443 |

The loss / accuracy curves, confusion matrix, and per-class F1 are saved to
`/kaggle/working/results/evaluation_results.png` when the notebook finishes.
Download that PNG from the Kaggle Output tab if you want the diagnostic
plots locally.

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Yacine-Naoui/Bird-sound-image-detector.git
cd Bird-sound-image-detector
pip install -r requirements.txt
```

CPU-only install (≈10× smaller download — fine for the GUI since inference
runs in milliseconds on a single image):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install pillow pygame
```

Place a trained checkpoint (e.g. `cub_classifier.pth`) at the repo root, or
keep it anywhere and select it via the GUI's file dialog.

### API key (xeno-canto)

Audio playback requires a free xeno-canto API key. The GUI works without
one (classification still functions), but every Play button will pop a
dialog telling you to set it.

1. Create a free account at <https://xeno-canto.org/account>.
2. On the same page, copy your API key.
3. Copy the example env file and paste in your key:

   ```bash
   cp .env.example .env
   # then edit .env and replace `your-key-here` with the key
   ```

   `.env` is gitignored — your key never gets committed.

Alternatively, you can export the variable in your shell instead of using
`.env` (the loader checks `os.environ` first):

```bash
export XENO_CANTO_API_KEY=<your key>
```

## Usage

### Running the GUI

```bash
python interface.py
```

Then:

1. **Load checkpoint** — click `Load checkpoint…` and choose your `.pth` file.
   The status bar shows which backbone and how many classes were loaded.
2. **Upload an image** — click `Upload image` and choose any bird photo
   (`.jpg`, `.png`, `.bmp`, `.tiff`, `.webp`).
3. **Classify** — click `Classify`. The top-1 prediction appears in the
   green card; the next four show as ranked rows with confidence bars.
4. **Play the call** — click `▶ Play call` next to any prediction. The
   button flips to `■ Stop` while playing. Click any other Play button to
   switch songs; the player only plays one at a time.

### Training your own model

Training is done in the [`train_cub.ipynb`](train_cub.ipynb) notebook on
Kaggle. To reproduce:

1. Create a new Kaggle notebook and upload `train_cub.ipynb`.
2. Settings → Accelerator → **GPU T4** (or P100/A100).
3. Add a CUB-200-2011 dataset as input (e.g. `wenewone/cub2002011`).
4. Run all. Training takes ≈35–45 min on a T4.
5. Commit the notebook to persist `/kaggle/working/cub_classifier.pth`,
   then download it from the Output tab.

The notebook materializes the `birdclassifier` package into the working
directory via `%%writefile` cells, so it's self-contained on Kaggle.

## Project structure

```
Bird-sound-image-detector/
├── interface.py                 # Tkinter GUI entrypoint
├── cub_classifier.pth           # Trained checkpoint (download from Kaggle)
├── train_cub.ipynb              # Kaggle training notebook
├── birdclassifier/              # Inference package
│   ├── __init__.py
│   ├── network.py               # BirdClassifier + backbone factory
│   ├── checkpoint.py            # load_checkpoint() with metadata handling
│   ├── inference.py             # Image preprocessing constants and transform
│   └── audio.py                 # xeno-canto API + pygame playback
└── docs/
    └── screenshots/             # Images referenced in this README
```

## Tech stack

- **PyTorch** + **torchvision** for the model and transforms
- **Pillow** for image loading and resizing
- **CustomTkinter** for the modern desktop GUI (rounded widgets, theming)
- **pygame** for audio playback
- **xeno-canto API** for fetching bird recordings on demand

## Acknowledgements

- [CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) —
  Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011).
- [EfficientNet-V2](https://arxiv.org/abs/2104.00298) — Tan, M. & Le, Q.
  (ICML 2021).
- [xeno-canto](https://xeno-canto.org) — community-collected bird recordings
  available under Creative Commons licenses.

---

## Adding the screenshots

To populate the images referenced above, run the GUI and capture three PNGs:

| File | What to capture |
|---|---|
| `docs/screenshots/{main,classified,playing}_dark.png` | Three states (startup / classified / playing) captured in dark theme. |
| `docs/screenshots/{main,classified,playing}_light.png` | Same three states captured in light theme. |

Drop all four files into [`docs/screenshots/`](docs/screenshots/) and the
README renders correctly with no other changes.
