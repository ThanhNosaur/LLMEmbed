# LLMEmbed: Tái lập Baseline Gốc & Cải tiến với Logit Adjustment

Repository này gồm đúng **2 phần trọng tâm** dựa trên bài báo **LLMEmbed: Rethinking Lightweight LLM’s Genuine Function in Text Classification** (Liu et al., ACL 2024):

1. **Mã nguồn gốc 100% của tác giả ([`LLMEmbed-ACL2024/`](LLMEmbed-ACL2024/))**: giữ nguyên toàn bộ code gốc để chạy lại baseline theo đúng cài đặt của bài báo.
2. **1 thực nghiệm cải tiến duy nhất ([`kaggle_experiment/`](kaggle_experiment/))**: tích hợp **AG-CMF + Logit Adjustment ($\tau = 1.0$, Menon et al., ICLR 2021)** trên tập phân loại đa lớp mất cân bằng **`R52`** (52 lớp, FP16, 100 epochs, 3 seeds `42/43/44`) và so sánh trực tiếp với **Baseline `#15`** trên cùng bộ embedding FP16.

---

## Cải tiến Thực nghiệm

Trên cùng bộ đặc trưng đóng băng **FP16** (`LLaMA-2-7B` + `BERT-large` + `RoBERTa-large`) của tập **`R52`**, thay đầu hợp nhất tĩnh `#15` và hàm mất mát `Cross-Entropy` chuẩn bằng:
- **AG-CMF (`Adaptive Gated Cross-Model Fusion`)**: chiếu chiều + self-attention giữa 3 nguồn embedding + gating + tương tác Hadamard ([`models.py`](kaggle_experiment/llmembed/models.py)).
- **Logit Adjustment (Menon et al., ICLR 2021, $\tau = 1.0$ mặc định)**: áp dụng nguyên bản công thức trong lúc huấn luyện ([`train.py`](kaggle_experiment/llmembed/train.py#L73-L77), [`train.py`](kaggle_experiment/llmembed/train.py#L183-L184)):

$$\mathcal{L}_{\text{LA}}(y, f(x)) = \text{CrossEntropy}\!\left(f(x) + \tau \log \pi,\, y\right), \quad \pi_c = \frac{N_c}{N}$$

---

## Kết quả So sánh trên `R52` (FP16, 100 epochs, 3 seeds `42/43/44`)

| Cấu hình | Tham số | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline gốc `#15`** (`LLMEmbed`, cùng cache FP16) | 25.89M | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **Cải tiến: `AG-CMF + Logit Adjustment (τ=1)`** | 29.02M | **96.04% ± 0.13%** | **80.24%** | **61.09%** | **89.17%** | **92.60%** |
| **Chênh lệch ($\Delta$)** | — | **+2.82 pp** | **+30.39 pp** | **+61.09 pp** | **+20.63 pp** | **+2.26 pp** |

- **Đối chiếu bài báo gốc (LLMEmbed, ACL 2024, Table 2, `#15` trên A100 FP16):** `95.68%` Accuracy trên `R52` → bản cải tiến đạt **`96.04%`** (`+0.36 pp`, lưu ý khác phần cứng/giao thức).
- **Nguồn số liệu & manifest chi tiết:** [`kaggle_experiment/reports/README.md`](kaggle_experiment/reports/README.md) và [`BaoCao_ThucNghiem_LLMEmbed.md`](BaoCao_ThucNghiem_LLMEmbed.md).

---

## Cấu trúc Thư mục

```text
LLMEmbed/
├── README.md                                  # Tài liệu tổng quan (tái lập & cải tiến)
├── BaoCao_ThucNghiem_LLMEmbed.md              # Báo cáo phân tích chi tiết thực nghiệm R52
├── LLMEmbed - Rethinking Lightweight ...pdf   # Bài báo gốc LLMEmbed (ACL 2024)
├── LLMEmbed-ACL2024/                          # Mã nguồn gốc 100% của nhóm tác giả (ACL 2024)
└── kaggle_experiment/                         # Mã nguồn & kết quả thực nghiệm cải tiến (R52 FP16)
    ├── llmembed_plusplus.ipynb                # Notebook tự chứa chạy trực tiếp trên Kaggle
    ├── llmembed/                              # Package Python (data, features, models, train, report, run)
    ├── reports/
    │   ├── README.md                          # Tổng hợp kết quả R52 FP16
    │   ├── r52_full_fp16_controls_v2/         # Manifest & CSV của Baseline #15 (và đối chứng)
    │   └── r52_full_fp16_la_v1/               # Manifest & CSV của AG-CMF + Logit Adjustment (τ=1)
    └── tests/test_experiments.py              # Unit tests
```

---

## Hướng dẫn Chạy Nhanh

### 1. Chạy lại Baseline theo đúng code gốc của tác giả (`LLMEmbed-ACL2024/`)
Xem hướng dẫn gốc trong [`LLMEmbed-ACL2024/README.md`](LLMEmbed-ACL2024/README.md) (trích xuất embedding `llama2_embedding/`, `bert_embedding/`, `roberta_embedding/`, sau đó chạy `python main.py`).

### 2. Chạy thực nghiệm cải tiến trên Kaggle (`kaggle_experiment/`)
1. Tải [`kaggle_experiment/llmembed_plusplus.ipynb`](kaggle_experiment/llmembed_plusplus.ipynb) lên Kaggle (bật **GPU T4 ×2**, **Internet**, và thêm `HF_TOKEN` trong **Kaggle Secrets**).
2. Hoặc chạy cục bộ qua CLI:
```bash
cd kaggle_experiment
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

---

## Tài liệu Tham khảo

1. **Liu, C., et al. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* ACL 2024. [PDF](https://aclanthology.org/2024.acl-long.433.pdf)
2. **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR 2021. [arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
