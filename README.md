# LLMEmbed: Tái lập & Thử nghiệm với Logit Adjustment (ICLR 2021)

Dự án thực hiện **2 mục tiêu chính** dựa trên bài báo **LLMEmbed: Rethinking Lightweight LLM’s Genuine Function in Text Classification** (Liu et al., ACL 2024):

1. **Tái lập (Reproduce) bài báo gốc LLMEmbed** trên tập phân loại đa lớp mất cân bằng **`R52`** (52 lớp, TextGCN split, FP16, 100 epochs, 3 seeds `42/43/44`).
2. **Tích hợp 1 phương pháp mới từ bài báo liên quan** — **Logit Adjustment** (Menon et al., *ICLR 2021*, *"Long-Tail Learning via Logit Adjustment"*) — vào pipeline huấn luyện của LLMEmbed (kết hợp đầu hợp nhất thích nghi **AG-CMF** và đối chứng 2×2 với **Matched MLP** cùng số tham số) trên **cùng 100% bộ embedding FP16** để so sánh công bằng.

---

## Phương pháp Tích hợp (Menon et al., ICLR 2021)

Giữ nguyên toàn bộ đặc trưng đóng băng trích xuất ở độ chính xác **FP16** (`LLaMA-2-7B` + `BERT-large` + `RoBERTa-large`), chúng tôi áp dụng nguyên bản **training-time Logit Adjustment loss** (Menon et al., ICLR 2021) với siêu tham số mặc định $\tau = 1.0$:

$$\mathcal{L}_{\text{LA}}(y, f(x)) = \text{CrossEntropy}\!\left(f(x) + \tau \log \pi,\, y\right), \quad \pi_c = \frac{N_c}{N}$$

- **Khi huấn luyện:** cộng trực tiếp $\tau \log \pi$ ($\tau = 1.0$) vào vector logits trước `CrossEntropyLoss` ([`train.py`](kaggle_experiment/llmembed/train.py#L73-L77), [`train.py`](kaggle_experiment/llmembed/train.py#L183-L184)).
- **Khi suy luận (val/test):** giữ nguyên dự đoán `argmax(logits)` chuẩn.
- **Đối chứng công bằng:** tất cả 7 cấu hình dùng chung 100% cache embedding FP16, cùng split, cùng `100 epochs`, cùng 3 seeds (`42/43/44`) và cùng tiêu chí chọn checkpoint theo `val_accuracy`.

---

## Kết quả So sánh trên `R52` (FP16, 100 epochs, 3 seeds `42/43/44`)

Chi tiết đầy đủ nằm tại [`BaoCao_ThucNghiem_LLMEmbed.md`](BaoCao_ThucNghiem_LLMEmbed.md) và [`kaggle_experiment/reports/README.md`](kaggle_experiment/reports/README.md):

| Nhóm | Cấu hình | Tham số | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tái lập LLMEmbed** | `exp4_ctrl_avgcat` (Table 1 #11 `Avg+Cat`) | 6.96M | 91.91% ± 0.08% | 42.54% | 0.00% | 52.75% | 87.62% |
| **Tái lập LLMEmbed** | `exp3` (Baseline gốc `#15`) | 25.89M | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **Đối chứng loss** | `exp4_ctrl_weighted` (`#15` + Weighted Loss) | 25.89M | 91.43% ± 0.38% | 74.09% | 54.35% | 83.41% | 86.61% |
| **Đối chứng kiến trúc** | `exp4_ctrl_mlp` (Matched MLP + CE) | 29.02M | 95.56% ± 0.04% | 72.77% | 39.09% | 89.59% | 92.47% |
| **Đối chứng kiến trúc** | `exp4` (AG-CMF + CE) | 29.02M | 95.81% ± 0.21% | 76.94% | 50.72% | **90.43%** | 91.53% |
| **+ Logit Adjustment (ICLR 2021)** | `exp4_ctrl_mlp_la` (Matched MLP + LA `τ=1`) | 29.02M | 95.99% ± 0.17% | 79.08% | 58.27% | 88.54% | **92.96%** |
| **+ Logit Adjustment (ICLR 2021)** | **`exp4_la` (AG-CMF + LA `τ=1`)** | **29.02M** | **96.04%** ± 0.13% | **80.24%** | **61.09%** | 89.17% | 92.60% |

### Điểm rút ra chính
- **So với tái lập `Baseline #15` trên cùng cache FP16:** `AG-CMF + Logit Adjustment (τ=1)` tăng **`+2.82 pp` Accuracy**, **`+30.39 pp` Macro-F1** và kéo **`Rare F1` từ `0.00%` lên `61.09%`**.
- **Tách bạch hiệu quả của Logit Adjustment (ICLR 2021):** khi gắn nguyên bản `LA (τ=1)`, cả `Matched MLP` (`+6.31 pp` Macro-F1, `+19.18 pp` Rare F1) lẫn `AG-CMF` (`+3.30 pp` Macro-F1, `+10.37 pp` Rare F1) đều cải thiện mạnh mà **không bị tụt Accuracy** như `Class-Weighted Loss`.
- **Đối chiếu tham khảo với bài báo gốc (LLMEmbed, ACL 2024, Table 2, `#15` trên A100 FP16):** `95.68%` Accuracy trên `R52` → `AG-CMF + LA (τ=1)` đạt **`96.04%`** (`+0.36 pp`, lưu ý khác phần cứng/giao thức).

---

## Cấu trúc Thư mục

```text
LLMEmbed/
├── README.md                                  # Tổng quan tái lập & thực nghiệm với Logit Adjustment
├── BaoCao_ThucNghiem_LLMEmbed.md              # Báo cáo thực nghiệm chi tiết (R52 FP16)
├── BanThao_LLMEmbed.md                        # Bản thảo thiết kế nghiên cứu & thực nghiệm
├── LLMEmbed - Rethinking Lightweight ...pdf   # Bài báo gốc LLMEmbed (ACL 2024)
├── LLMEmbed-ACL2024/                          # Mã nguồn gốc của nhóm tác giả (ACL 2024)
└── kaggle_experiment/                         # Hệ thống thực nghiệm tái lập & mở rộng trên Kaggle
    ├── README.md                              # Hướng dẫn chi tiết CLI & cấu hình Kaggle
    ├── requirements.txt                       # Thư viện phụ thuộc
    ├── llmembed_plusplus.ipynb                # Notebook tự chứa (standalone) chạy trên Kaggle
    ├── make_plusplus_notebook.py              # Script đóng gói notebook độc lập
    ├── llmembed/                              # Package Python (data, features, models, train, report, run)
    ├── reports/                               # Chỉ giữ kết quả thực nghiệm R52 FP16
    │   ├── README.md                          # Bảng tổng hợp kết quả R52 FP16
    │   ├── r52_full_fp16_controls_v2/         # Tái lập (#11, #15) & đối chứng CE / Weighted Loss
    │   └── r52_full_fp16_la_v1/               # Kết quả Logit Adjustment (ICLR 2021, τ=1)
    └── tests/
        └── test_experiments.py                # 15 unit tests kiểm chứng pipeline
```

---

## Hướng dẫn Chạy Nhanh

### 1. Chạy trên Kaggle Notebook
1. Tải [`kaggle_experiment/llmembed_plusplus.ipynb`](kaggle_experiment/llmembed_plusplus.ipynb) lên Kaggle Notebook.
2. Bật **GPU T4 ×2**, bật **Internet**, và thêm `HF_TOKEN` trong **Kaggle Secrets** (để tải `meta-llama/Llama-2-7b-hf`).
3. Chạy ở chế độ `RUN_MODE = 'smoke'` (kiểm tra nhanh) hoặc `RUN_MODE = 'full'` (đầy đủ).

### 2. Chạy qua CLI tại máy cục bộ
```bash
cd kaggle_experiment
pip install -r requirements.txt
python -m llmembed.run --plan
python -m unittest discover -s tests -v
```

---

## Tài liệu Tham khảo

1. **Liu, C., et al. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024). [PDF](https://aclanthology.org/2024.acl-long.433.pdf)
2. **Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment.* International Conference on Learning Representations (ICLR 2021). [arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
