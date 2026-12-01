# LLMEmbed & LLMEmbed++

Dự án nghiên cứu, tái lập và mở rộng bài báo **LLMEmbed: Rethinking Lightweight LLM’s Genuine Function in Text Classification** (ACL 2024).

Bên cạnh việc lưu trữ mã nguồn gốc của nhóm tác giả, repository này triển khai kiến trúc mở rộng **LLMEmbed++** (**Adaptive Gated Cross-Model Fusion — AG-CMF** kết hợp **Logit Adjustment `τ=1`**) nhằm giải quyết nút thắt hợp nhất đa mô hình và suy giảm lớp hiếm trên phân loại văn bản mất cân bằng mạnh (`R52`).

---

## Cấu trúc Thư mục

```text
LLMEmbed/
├── README.md                                  # Tài liệu tổng quan dự án
├── BaoCao_ThucNghiem_LLMEmbed.md              # Báo cáo thực nghiệm chính (R52 FP16)
├── BanThao_LLMEmbed.md                        # Bản thảo thiết kế nghiên cứu & thực nghiệm LLMEmbed++
├── LLMEmbed - Rethinking Lightweight ...pdf   # Bài báo gốc LLMEmbed (ACL 2024)
├── LLMEmbed-ACL2024/                          # Mã nguồn gốc của nhóm tác giả (ACL 2024)
│   ├── bert_embedding/                        # Trích xuất đặc trưng BERT-large
│   ├── llama2_embedding/                      # Trích xuất đặc trưng LLaMA-2-7B
│   ├── roberta_embedding/                     # Trích xuất đặc trưng RoBERTa-large
│   ├── DownstreamModel.py                     # Kiến trúc Classifier Head gốc (cấu hình #15)
│   ├── MyDataset.py                           # Bộ nạp dữ liệu đặc trưng
│   ├── main.py                                # Điểm vào huấn luyện/đánh giá gốc
│   ├── model_op.py                            # Huấn luyện phân loại nhị phân (SST-2, MR)
│   └── model_op_multi.py                      # Huấn luyện phân loại đa lớp (AGNews, R8, R52)
└── kaggle_experiment/                         # Triển khai LLMEmbed++ & hệ thống thực nghiệm Kaggle
    ├── README.md                              # Hướng dẫn chi tiết thực nghiệm, CLI & cấu hình Kaggle
    ├── requirements.txt                       # Các thư viện phụ thuộc chuẩn hóa
    ├── llmembed_plusplus.ipynb                # Notebook tự chứa (standalone) chạy trực tiếp trên Kaggle
    ├── make_plusplus_notebook.py              # Script đóng gói mã nguồn vào notebook độc lập
    ├── llmembed/                              # Package Python cốt lõi của LLMEmbed++
    │   ├── data.py                            # Tải dữ liệu, kiểm chứng SHA256 & chia train/val/test
    │   ├── features.py                        # Trích xuất đặc trưng đa tầng, CoT Prompt, chunking & memmap cache
    │   ├── models.py                          # 15 phép fusion Bảng 1, ChunkPool & Adaptive Gated Fusion (AG-CMF)
    │   ├── train.py                           # Huấn luyện Classifier Head, Logit Adjustment & khôi phục checkpoint
    │   ├── report.py                          # Tổng hợp kết quả CSV, tính độ lệch chuẩn & vẽ biểu đồ giải thích
    │   └── run.py                             # Giao diện dòng lệnh (CLI) điều phối toàn bộ pipeline
    ├── reports/                               # Kết quả thực nghiệm tốt nhất & đối chứng trực tiếp trên R52 FP16
    │   ├── README.md                          # Bảng tổng hợp kết quả R52 FP16
    │   ├── r52_full_fp16_controls_v2/         # Đối chứng trực tiếp (CE & Weighted Loss) trên cùng cache FP16
    │   └── r52_full_fp16_la_v1/               # Kết quả tốt nhất: AG-CMF + LA (τ=1) vs Matched MLP + LA (τ=1)
    └── tests/                                 # Bộ kiểm thử tự động (Unit Tests)
        └── test_experiments.py
```

> **Lưu ý:** Để repository gọn và tập trung, thư mục [`kaggle_experiment/reports/`](kaggle_experiment/reports/README.md) chỉ giữ lại thực nghiệm tốt nhất trên **`R52` (FP16)** cùng các cấu hình đối chứng trực tiếp trên cùng cache embedding. Toàn bộ các lượt chạy đa tập dữ liệu trước đó (`SST-2`, `MR`, `AGNews`, `R8`, `Ohsumed`, NF4) vẫn được lưu nguyên vẹn trong lịch sử git (`fc5063c`, `f83d2b7`).

---

## Kết quả Thực nghiệm Tốt nhất (`R52` — FP16, 100 epochs, 3 seeds `42/43/44`)

Tất cả 7 cấu hình bên dưới dùng chung **100% cùng bộ embedding FP16** (`LLaMA-2-7B` tầng `16/20/24/28/32` + `BERT-large` + `RoBERTa-large` với CoT prompt & overlapping chunking), cùng split TextGCN (`52` lớp), 100 epoch, seeds `42/43/44` và cùng tiêu chí chọn checkpoint theo `val_accuracy`. Chi tiết xem tại [`BaoCao_ThucNghiem_LLMEmbed.md`](BaoCao_ThucNghiem_LLMEmbed.md) và [`kaggle_experiment/reports/README.md`](kaggle_experiment/reports/README.md):

| Cấu hình | Tham số | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp4_ctrl_avgcat` (Table 1 #11 `Avg+Cat`) | 6.96M | 91.91% ± 0.08% | 42.54% | 0.00% | 52.75% | 87.62% |
| `exp3` (Baseline #15) | 25.89M | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| `exp4_ctrl_weighted` (#15 + Weighted Loss) | 25.89M | 91.43% ± 0.38% | 74.09% | 54.35% | 83.41% | 86.61% |
| `exp4_ctrl_mlp` (Matched MLP + CE) | 29.02M | 95.56% ± 0.04% | 72.77% | 39.09% | 89.59% | 92.47% |
| `exp4` (AG-CMF + CE) | 29.02M | 95.81% ± 0.21% | 76.94% | 50.72% | **90.43%** | 91.53% |
| `exp4_ctrl_mlp_la` (Matched MLP + LA τ=1) | 29.02M | 95.99% ± 0.17% | 79.08% | 58.27% | 88.54% | **92.96%** |
| **`exp4_la` (AG-CMF + LA τ=1)** | 29.02M | **96.04%** ± 0.13% | **80.24%** | **61.09%** | 89.17% | 92.60% |

- So với `Baseline #15` trên cùng cache FP16: **`+2.82 pp` Accuracy**, **`+30.39 pp` Macro-F1**, và **`+61.09 pp` Rare F1** (từ `0.00%` lên `61.09%`).
- So với `Matched MLP + LA (τ=1)` cùng số tham số (`29.02M`): **`+1.16 pp` Macro-F1** và **`+2.82 pp` Rare F1**.
- Đối chiếu tham khảo với bài báo gốc **LLMEmbed (ACL 2024, Table 2, #15 trên A100 FP16)**: `95.68%` Accuracy trên R52 (`+0.36 pp`, lưu ý khác phần cứng/giao thức).

---

## Hướng dẫn Sử dụng Nhanh

### 1. Chạy trên Kaggle Notebook
1. Tải file [`kaggle_experiment/llmembed_plusplus.ipynb`](kaggle_experiment/llmembed_plusplus.ipynb) lên Kaggle Notebook.
2. Bật **GPU T4 ×2**, bật **Internet**, và cấu hình biến `HF_TOKEN` trong **Kaggle Secrets** (để tải `meta-llama/Llama-2-7b-hf`).
3. Chỉnh `RUN_MODE = 'smoke'` để kiểm tra nhanh hoặc `RUN_MODE = 'full'` để chạy thực nghiệm đầy đủ.

### 2. Chạy qua dòng lệnh (CLI) tại máy cục bộ
```bash
cd kaggle_experiment
pip install -r requirements.txt

# Xem kế hoạch thực nghiệm (không tải model/dữ liệu)
python -m llmembed.run --plan

# Chạy bộ kiểm thử tự động (Unit Tests)
python -m unittest discover -s tests -v

# Tái đóng gói notebook độc lập sau khi chỉnh sửa mã nguồn
python make_plusplus_notebook.py
```

Xem thêm hướng dẫn chi tiết về tham số dòng lệnh, cơ chế lưu cache `float16` memmap và quy chuẩn đánh giá tại [`kaggle_experiment/README.md`](kaggle_experiment/README.md).
