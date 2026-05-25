# Hướng dẫn bắt đầu — cho người mới clone

> *Bạn vừa `git clone` repo này về. Hướng dẫn này đưa bạn từ con số 0 đến demo chạy được trong ~10 phút (chưa tính tải dataset tuỳ chọn).*

Bản tiếng Anh của hướng dẫn này ở [`GETTING_STARTED.md`](GETTING_STARTED.md). Xem spec đầy đủ của project ở [`CLAUDE.md`](CLAUDE.md); xem quy ước kỹ thuật chi tiết ở [`README.md`](README.md).

---

## Repo chứa sẵn những gì

Repository được commit kèm mọi thứ **trừ các trọng số pretrained lớn và dataset**:

| Mô hình | Version | Nguồn | Dung lượng | Có trong git? |
|---|---|---|---|---|
| SRCNN | `v2` | Huấn luyện từ đầu trên DIV2K (10 epoch CPU) | 82 KB | ✅ có |
| ESRGAN | `v1` | Chính thức `RRDB_ESRGAN_x4.pth` (Wang 2018) | 64 MB | ❌ zip riêng |
| Real-ESRGAN | `v1` | Chính thức `RealESRGAN_x4plus.pth` (Wang 2021) | 64 MB | ❌ zip riêng |
| SwinIR | `v1` | Chính thức `001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth` (Liang 2021) | 57 MB | ❌ zip riêng |

Cũng được track: benchmark CSV (`results/benchmark_final.csv`), cả 5 hình ảnh report (`report/figures/F1–F5.png`), báo cáo đầy đủ tiếng Anh và tiếng Việt (`report/report.md`, `report/report.vi.md`), HTML đã render (`report/*.html`), 5 Jupyter notebook step-by-step (`notebooks/`), và checkpoint SRCNN nhỏ.

**Không được track (~8 GB):** dataset DIV2K + các tập benchmark. Chỉ cần tải về nếu bạn muốn chạy lại benchmark hoặc tự huấn luyện SRCNN.

**Không được track (~185 MB):** ba pretrained checkpoint lớn (ESRGAN, Real-ESRGAN, SwinIR). Xem mục tiếp theo.

---

## Lấy trọng số pretrained

Ba file `.pth` lớn (~185 MB tổng) được phân phối **ngoài git** vì push HTTPS từ mạng nhà liên tục bị timeout ở khoảng ~150 MB. Hai cách lấy:

### Cách 1 — tải từ GitHub Releases (khuyến nghị)

Zip được attach vào release [`v1.0.0`](https://github.com/haihpse150218/Super-Resolution/releases/tag/v1.0.0) (161 MB). Một dòng lệnh từ thư mục gốc repo:

```bash
curl -L -o pretrained_weights.zip \
    https://github.com/haihpse150218/Super-Resolution/releases/download/v1.0.0/pretrained_weights.zip
unzip pretrained_weights.zip                # giải nén 3 file vào đúng vị trí
rm pretrained_weights.zip                   # cleanup tuỳ chọn

# Verify:
ls -lh deeplearning/checkpoints/esrgan/v1/weights.pth        # ~64 MB
ls -lh deeplearning/checkpoints/realesrgan/v1/weights.pth    # ~64 MB
ls -lh deeplearning/checkpoints/swinir/v1/weights.pth        # ~57 MB
```

Đường dẫn đích mong đợi (theo `registry.json`):

```
deeplearning/checkpoints/esrgan/v1/weights.pth
deeplearning/checkpoints/realesrgan/v1/weights.pth
deeplearning/checkpoints/swinir/v1/weights.pth
```

### Cách 2 — đăng ký lại từ nguồn chính thức

Nếu không lấy được zip, cả ba đều public:

```bash
# ESRGAN — tải RRDB_ESRGAN_x4.pth từ https://github.com/xinntao/ESRGAN
python scripts/register_esrgan_pretrained.py --model esrgan \
    --weights /path/to/RRDB_ESRGAN_x4.pth

# Real-ESRGAN — tải RealESRGAN_x4plus.pth từ
# https://github.com/xinntao/Real-ESRGAN/releases
python scripts/register_esrgan_pretrained.py --model realesrgan \
    --weights /path/to/RealESRGAN_x4plus.pth

# SwinIR — tự động tải từ official release lần chạy đầu tiên
python scripts/register_swinir_pretrained.py
```

Mỗi script copy weights vào đúng slot registry, chạy các tập test, và cập nhật `registry.json`. Đăng ký lại đòi hỏi dataset đã tải trước (Cách D ở dưới).

Không có 3 weights này, các hướng A/B (demo và report) **vẫn chạy được với SRCNN nhỏ và các baseline cổ điển**, nhưng các dòng ESRGAN / Real-ESRGAN / SwinIR trong comparison sẽ vắng mặt.

---

## Yêu cầu trước

- **Python 3.10 trở lên** (project xây trên 3.12)
- **~250 MB ổ trống** sau khi clone (hoặc +8 GB nếu tải dataset)
- **Git** (bạn có rồi — vừa clone xong)
- **Bash** (Linux/macOS native; Windows dùng Git Bash hoặc WSL)
- Không cần GPU — mọi thứ chạy trên CPU. Mô hình deep chậm hơn (~1 giây/ảnh) nhưng vẫn hoạt động. Có CUDA thì ESRGAN/SwinIR xuống còn ~30 ms/ảnh.

---

## Setup 5 phút

### 1. Tạo virtual environment

```bash
python -m venv .venv

# kích hoạt
source .venv/bin/activate           # Linux / macOS / Git Bash
# hoặc
.venv\Scripts\activate              # Windows PowerShell / cmd
```

### 2. Cài dependencies

```bash
pip install -r requirements.txt
python scripts/patch_basicsr.py     # patch tương thích torchvision cho BasicSR (chạy 1 lần)
```

Nếu `pip` chậm, người dùng GPU nên cài PyTorch wheel khớp CUDA trước từ <https://pytorch.org/get-started/locally/> rồi mới chạy `pip install -r requirements.txt`.

### 3. Verify trọng số load được và metrics hoạt động

```bash
python -c "
from deeplearning.infer import load_model
from shared.metrics import psnr
import torch
for m in ['srcnn', 'swinir', 'esrgan', 'realesrgan']:
    net, _ = load_model(m, device=torch.device('cpu'))
    print(f'{m:>12} OK · {sum(p.numel() for p in net.parameters())/1e6:.2f}M params')
print('LPIPS backbone se tu download (~5 MB) khi goi metrics lan dau')
"
```

Kết quả mong đợi: 4 dòng `OK`, mỗi dòng một model đã đăng ký.

---

## Chọn hướng khám phá

### Hướng A — chỉ xem demo (không cần tải data)

Demo cho bạn upload ảnh bất kỳ và xem cả 8 phương pháp tái tạo bản giảm độ phân giải 4× của nó.

```bash
bash start_app.sh                       # mặc định: 127.0.0.1:7862
# hoặc: python app.py --host 127.0.0.1 --port 7862
```

Mở <http://127.0.0.1:7862/> trong browser. Kéo thả 1 ảnh (HR) vào, bấm **RECONSTRUCT**, và xem các panel màu theo family xuất hiện dần. Bên dưới strip là PD-plane và bar chart hiển thị live đánh đổi nhận thức–méo cho ảnh của bạn.

### Hướng B — đọc báo cáo

Hai cách:

- **HTML (đẹp):** mở `report/report.html` (tiếng Anh) hoặc `report/report.vi.html` (tiếng Việt) trong browser. Cả hai đều self-contained — hình ảnh nhúng base64, không có broken link.
- **Markdown (text):** đọc trực tiếp `report/report.md`. GitHub cũng render đẹp.

Trang phụ companion: `report/demo.html` là một trang gallery tĩnh bổ trợ báo cáo — hiển thị 4 family với card màu, SVG perception–distortion plane (32 dots từ benchmark), và registry của 8 phương pháp.

### Hướng C — chạy từng cell qua notebook

5 notebook trong `notebooks/` được thiết kế để chạy top-to-bottom và giải thích project theo 5 phần.

```bash
pip install jupyter      # nếu chưa có
jupyter notebook notebooks/
```

| # | Notebook | Có load model? | Thời gian xấp xỉ |
|---|---|---|---|
| 01 | `01_data_and_degradation.ipynb` | không | 10 giây |
| 02 | `02_metrics.ipynb` | có (ESRGAN 1 lần) | 30 giây |
| 03 | `03_methods_comparison.ipynb` | có (cả 4 model deep) | 60–90 giây |
| 04 | `04_perception_distortion.ipynb` | không (đọc CSV) | 5 giây |
| 05 | `05_degradation_mismatch.ipynb` | có (ESRGAN + Real-ESRGAN) | 30 giây |

Bắt đầu từ notebook **04** nếu muốn xem câu chuyện chính mà không phải đợi load model.

### Hướng D — chạy lại toàn bộ benchmark

Chỉ khi bạn muốn verify lại các con số trong `results/benchmark_final.csv` từ đầu. Cần dataset (xem mục sau).

```bash
# 1. tải data — bước ~8 GB
bash download_data.sh
#    trên Windows:  python scripts/fetch_div2k.py + python scripts/fetch_set5.py

# 2. eval mọi phương pháp trên mọi tập test
python eval.py --methods bicubic lanczos srcnn swinir esrgan realesrgan \
    --sets Set5 Set14 BSD100 Urban100

# 3. ghép vào bảng cuối
python scripts/merge_benchmark.py
```

Thời gian chạy ước trên CPU: ~30 phút mỗi model deep mỗi benchmark. Dùng máy GPU nếu có thể.

---

## Lỗi thường gặp

| Triệu chứng | Cách sửa |
|---|---|
| Lỗi import `BasicSR` đề cập `torchvision.transforms.functional_tensor` | Chạy `python scripts/patch_basicsr.py` 1 lần — nó patch một import bị deprecated trong BasicSR. An toàn để chạy lại. |
| `FileNotFoundError: data/test/Set5/HR/head.png` khi chạy notebook | Data không được commit. Hoặc chạy `bash download_data.sh` (khuyến nghị), hoặc dùng demo (hướng A) chỉ cần kéo thả ảnh HR bất kỳ. |
| Không tìm thấy `gradio` khi chạy `app.py` | `pip install gradio` — requirements file đã pin nó, nhưng một số môi trường bỏ qua dep tuỳ chọn. |
| Port 7862 đang được dùng | Hoặc `bash start_app.sh --port 7860`, hoặc kill process: Linux/macOS `lsof -ti:7862 \| xargs kill`; Windows `netstat -ano \| findstr 7862` rồi `taskkill /PID <pid> /F`. |
| ESRGAN / SwinIR inference chậm khủng khiếp | Bình thường trên CPU (~1–1.5 giây mỗi 64×64 LR). Dùng tương tác thì ưu tiên input nhỏ (≤256×256 HR). Chạy batch nên dùng GPU. |
| Notebook không tìm được project (`can't find repo root`) | Đảm bảo bạn launch `jupyter` từ project root hoặc thư mục con của nó. Cell setup sẽ đi lên tìm `CLAUDE.md`. |

---

## Cấu trúc project — tóm tắt 1 màn hình

```
super-res/
├── CLAUDE.md            spec đầy đủ — đọc trước cho deep dive
├── README.md            tham chiếu toàn diện (CLI, quy ước, mọi path)
├── GETTING_STARTED.md   file này (bản tiếng Anh)
├── GETTING_STARTED.vi.md file này (bản tiếng Việt)
├── start_app.sh         chạy Gradio demo trên port 7862
├── download_data.sh     tải DIV2K + các tập benchmark (~8 GB)
├── app.py               Gradio demo với panel màu theo family + charts
├── eval.py              sinh benchmark → results/benchmark*.{csv,md}
├── registry.json        nguồn sự thật cho con trỏ `latest` của mỗi model
├── requirements.txt
│
├── shared/              degrade · datasets · metrics · viz  (dùng bởi tất cả)
├── classic/             nearest · bilinear · bicubic · lanczos  (không train)
├── deeplearning/        models/ · configs/ · train.py · infer.py · registry.py
│   └── checkpoints/     srcnn/v2/, esrgan/v1/, realesrgan/v1/, swinir/v1/
│                        mỗi cái: weights.pth + config.yaml + metrics.json + meta.json
├── scripts/             tiện ích benchmark/profile/sinh hình + builder
├── notebooks/           5 notebook học step-by-step
├── report/              report.md (EN), report.vi.md (VI), *.html, figures/, demo.html
└── results/             benchmark CSV/MD, grids/, profile, screenshot UI
```

---

## Bước tiếp theo

- Đọc lướt **CLAUDE.md** để hiểu triết lý project (câu hỏi "vì sao")
- Đọc lướt **README.md** để xem toàn bộ CLI surface (câu hỏi "làm thế nào")
- Đọc **report/report.vi.md** để xem phân tích (câu hỏi "tìm thấy gì")

Câu hỏi hoặc lỗi? Xem issue tracker trên GitHub remote bạn đã clone từ đó.
