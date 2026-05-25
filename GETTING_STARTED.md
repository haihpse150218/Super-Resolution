# Getting started — for cloners

> *You just `git clone`'d the repo. This guide gets you from zero to a working demo in ~10 minutes (excluding the optional dataset download).*

The Vietnamese version of this guide is at [`GETTING_STARTED.vi.md`](GETTING_STARTED.vi.md). For the full project spec see [`CLAUDE.md`](CLAUDE.md); for deep technical conventions see [`README.md`](README.md).

---

## What you get from the clone

The repository ships with everything **except the large pretrained weights and the datasets**:

| Method | Version | Source | Size | Tracked in git? |
|---|---|---|---|---|
| SRCNN | `v2` | Trained from scratch on DIV2K (10 epochs CPU) | 82 KB | ✅ yes |
| ESRGAN | `v1` | Official `RRDB_ESRGAN_x4.pth` (Wang 2018) | 64 MB | ❌ separate zip |
| Real-ESRGAN | `v1` | Official `RealESRGAN_x4plus.pth` (Wang 2021) | 64 MB | ❌ separate zip |
| SwinIR | `v1` | Official `001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth` (Liang 2021) | 57 MB | ❌ separate zip |

Also tracked: benchmark CSVs (`results/benchmark_final.csv`), all 5 report figures (`report/figures/F1–F5.png`), full reports in English and Vietnamese (`report/report.md`, `report/report.vi.md`), rendered HTML (`report/*.html`), 5 step-by-step Jupyter notebooks (`notebooks/`), and the small SRCNN checkpoint.

**Not tracked (~8 GB):** the DIV2K + benchmark image datasets. Download them only if you want to re-run the benchmark or train SRCNN yourself.

**Not tracked (~185 MB):** the three large pretrained checkpoints (ESRGAN, Real-ESRGAN, SwinIR). See the next section.

---

## Getting the pretrained weights

The repo's three large `.pth` files (~185 MB combined) are distributed **outside git** because the home-network HTTPS push to GitHub kept timing out at ~150 MB. Two ways to get them:

### Option 1 — download from GitHub Releases (recommended)

The zip is attached to release [`v1.0.0`](https://github.com/haihpse150218/Super-Resolution/releases/tag/v1.0.0) (161 MB). One-liner from the repo root:

```bash
curl -L -o pretrained_weights.zip \
    https://github.com/haihpse150218/Super-Resolution/releases/download/v1.0.0/pretrained_weights.zip
unzip pretrained_weights.zip                # extracts the 3 files into their expected paths
rm pretrained_weights.zip                   # optional cleanup

# Verify:
ls -lh deeplearning/checkpoints/esrgan/v1/weights.pth        # ~64 MB
ls -lh deeplearning/checkpoints/realesrgan/v1/weights.pth    # ~64 MB
ls -lh deeplearning/checkpoints/swinir/v1/weights.pth        # ~57 MB
```

The expected destination paths (used by `registry.json`):

```
deeplearning/checkpoints/esrgan/v1/weights.pth
deeplearning/checkpoints/realesrgan/v1/weights.pth
deeplearning/checkpoints/swinir/v1/weights.pth
```

### Option 2 — re-register from the official upstream sources

If you can't get the zip, all three are public:

```bash
# ESRGAN — download RRDB_ESRGAN_x4.pth from https://github.com/xinntao/ESRGAN
python scripts/register_esrgan_pretrained.py --model esrgan \
    --weights /path/to/RRDB_ESRGAN_x4.pth

# Real-ESRGAN — download RealESRGAN_x4plus.pth from
# https://github.com/xinntao/Real-ESRGAN/releases
python scripts/register_esrgan_pretrained.py --model realesrgan \
    --weights /path/to/RealESRGAN_x4plus.pth

# SwinIR — auto-downloads from the official release on first run
python scripts/register_swinir_pretrained.py
```

Each script copies the weights into the right registry slot, runs the test sets, and updates `registry.json`. Re-registration requires the datasets to be downloaded first (Option D below).

Without these weights, paths A/B (demo and report) **still work for the small SRCNN model and the classical baselines**, but ESRGAN / Real-ESRGAN / SwinIR rows in the comparison will be absent.

---

## Prerequisites

- **Python 3.10 or newer** (project was built on 3.12)
- **~250 MB free disk** after clone (or +8 GB if you download the datasets)
- **Git** (you already have it — you cloned the repo)
- **Bash** (Linux/macOS native; Windows users use Git Bash or WSL)
- No GPU required — everything runs on CPU. Deep models are slower (~1 s/image) but functional. With CUDA, ESRGAN/SwinIR drop to ~30 ms/image.

---

## 5-minute setup

### 1. Create a virtual environment

```bash
python -m venv .venv

# activate it
source .venv/bin/activate           # Linux / macOS / Git Bash
# or
.venv\Scripts\activate              # Windows PowerShell / cmd
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python scripts/patch_basicsr.py     # one-time torchvision-compat fix for BasicSR
```

If `pip` is slow, GPU users should first install a CUDA-matched PyTorch wheel from <https://pytorch.org/get-started/locally/> and then re-run the `pip install -r requirements.txt`.

### 3. Verify the weights load and the metrics work

```bash
python -c "
from deeplearning.infer import load_model
from shared.metrics import psnr
import torch
for m in ['srcnn', 'swinir', 'esrgan', 'realesrgan']:
    net, _ = load_model(m, device=torch.device('cpu'))
    print(f'{m:>12} OK · {sum(p.numel() for p in net.parameters())/1e6:.2f}M params')
print('LPIPS backbone will download (~5 MB) on first metrics call')
"
```

Expected output: four `OK` lines, one per registered model.

---

## Pick your path

### Path A — just see the demo (no data download)

The demo lets you upload any image and watch all 8 methods reconstruct a 4× downscaled version of it.

```bash
bash start_app.sh                       # default: 127.0.0.1:7862
# or: python app.py --host 127.0.0.1 --port 7862
```

Open <http://127.0.0.1:7862/> in your browser. Drop in any photo (HR), click **RECONSTRUCT**, and watch the family-coloured panels appear progressively. The PD-plane and ranking bars below the strip show the perception–distortion tradeoff live for your image.

### Path B — read the report

Two ways:

- **HTML (pretty):** open `report/report.html` (English) or `report/report.vi.html` (Vietnamese) in any browser. Both are self-contained — figures are base64-embedded, no broken links.
- **Markdown (text):** read `report/report.md` directly. GitHub renders it nicely too.

Companion gallery: `report/demo.html` is a static report-supplement page that shows the 4 method families with colour-coded cards, a perception–distortion SVG plane (32 dots from the benchmark), and the 8-method registry.

### Path C — step through the notebooks

The five notebooks in `notebooks/` are designed to be executed top-to-bottom and explain the project in five chunks.

```bash
pip install jupyter      # if not already installed
jupyter notebook notebooks/
```

| # | Notebook | Loads models? | Approx run time |
|---|---|---|---|
| 01 | `01_data_and_degradation.ipynb` | no | 10 s |
| 02 | `02_metrics.ipynb` | yes (ESRGAN once) | 30 s |
| 03 | `03_methods_comparison.ipynb` | yes (all 4 deep models) | 60–90 s |
| 04 | `04_perception_distortion.ipynb` | no (reads CSV) | 5 s |
| 05 | `05_degradation_mismatch.ipynb` | yes (ESRGAN + Real-ESRGAN) | 30 s |

Start with notebook **04** if you want the headline story without waiting for model loads.

### Path D — re-run the full benchmark

Only if you want to verify the numbers in `results/benchmark_final.csv` from scratch. Requires the datasets (see next section).

```bash
# 1. download data — this is the ~8 GB step
bash download_data.sh
#    on Windows:  python scripts/fetch_div2k.py + python scripts/fetch_set5.py

# 2. eval every method on every test set
python eval.py --methods bicubic lanczos srcnn swinir esrgan realesrgan \
    --sets Set5 Set14 BSD100 Urban100

# 3. stitch into the final table
python scripts/merge_benchmark.py
```

Expected runtime on CPU: ~30 minutes per deep model per benchmark. Use a GPU box if you can.

---

## Common issues

| Symptom | Fix |
|---|---|
| `BasicSR` import error mentioning `torchvision.transforms.functional_tensor` | Run `python scripts/patch_basicsr.py` once — it patches a deprecated import in BasicSR. Safe to re-run. |
| `FileNotFoundError: data/test/Set5/HR/head.png` when running notebooks | The data isn't checked in. Either run `bash download_data.sh` (recommended) or use the demo (path A) which only needs you to drop in any HR image. |
| `gradio` not found when launching `app.py` | `pip install gradio` — the requirements file pins it, but some environments skip optional deps. |
| Port 7862 already in use | Either `bash start_app.sh --port 7860` or kill the existing process: on Linux/macOS `lsof -ti:7862 \| xargs kill`; on Windows `netstat -ano \| findstr 7862` then `taskkill /PID <pid> /F`. |
| ESRGAN / SwinIR inference is painfully slow | Expected on CPU (~1–1.5 s per 64×64 LR). For interactive use, prefer a small input (≤256×256 HR). For batch runs, use a GPU box. |
| Notebook can't find the project (`can't find repo root`) | Make sure you launched `jupyter` from the project root or a subdirectory of it. The setup cell walks up looking for `CLAUDE.md`. |

---

## Project layout — one-screen summary

```
super-res/
├── CLAUDE.md            full spec — start here for the deep dive
├── README.md            comprehensive reference (CLI, conventions, all paths)
├── GETTING_STARTED.md   this file
├── start_app.sh         launches the Gradio demo on port 7862
├── download_data.sh     downloads DIV2K + benchmark sets (~8 GB)
├── app.py               Gradio demo with family-colored panels + charts
├── eval.py              benchmark generator → results/benchmark*.{csv,md}
├── registry.json        source of truth for `latest` model versions
├── requirements.txt
│
├── shared/              degrade · datasets · metrics · viz  (used by everything)
├── classic/             nearest · bilinear · bicubic · lanczos  (no training)
├── deeplearning/        models/ · configs/ · train.py · infer.py · registry.py
│   └── checkpoints/     srcnn/v2/, esrgan/v1/, realesrgan/v1/, swinir/v1/
│                        each: weights.pth + config.yaml + metrics.json + meta.json
├── scripts/             benchmark/profiling/figure-generation utilities + builders
├── notebooks/           5 step-by-step learning notebooks
├── report/              report.md (EN), report.vi.md (VI), *.html, figures/, demo.html
└── results/             benchmark CSVs/MDs, grids/, profile, ui screenshots
```

---

## Next steps

- Skim **CLAUDE.md** for the project philosophy (the "why")
- Skim **README.md** for the full CLI surface (the "how")
- Read **report/report.md** for the analysis (the "what we found")

Questions or issues? Check the project's issue tracker on the GitHub remote you cloned from.
