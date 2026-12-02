# LLMEmbed: Tái lập Baseline Gốc, So sánh LLM2Vec & Chạy trên Dữ liệu Mới

Repository này lưu trữ **mã nguồn gốc 100% của bài báo LLMEmbed (Liu et al., ACL 2024)** cùng các kịch bản thực nghiệm gọn nhẹ trên Kaggle:

1. **Mã nguồn gốc 100% của tác giả ([`LLMEmbed-ACL2024/`](LLMEmbed-ACL2024/))**: giữ nguyên toàn bộ code gốc để chạy lại baseline theo đúng cài đặt của bài báo.
2. **Thử nghiệm 1 bài báo khác nguyên bản trên cùng tập `R52` ([`kaggle_experiment/llm2vec_r52.ipynb`](kaggle_experiment/llm2vec_r52.ipynb))**: chạy nguyên bản **LLM2Vec** (BehnamGhader et al., *COLM 2024*, `McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised`, công khai không cần `HF_TOKEN`) trên đúng split TextGCN của **`R52`** để so sánh trực tiếp với LLMEmbed.
3. **Chạy lại 100% bài gốc trên dữ liệu mới ([`kaggle_experiment/llmembed_author_ohsumed.ipynb`](kaggle_experiment/llmembed_author_ohsumed.ipynb))**: chạy nguyên cấu hình gốc `exp0` (`#15 Cat+Co+Avg+Cat`, `Llama-2-7b-chat-hf`, `--protocol author`, FP16, 100 epochs) trên tập dữ liệu y khoa **`Ohsumed`** (`23` lớp — không có trong bài báo gốc ACL 2024).
4. **Cải tiến trực tiếp trên `R52` ([`kaggle_experiment/llmembed_plusplus.ipynb`](kaggle_experiment/llmembed_plusplus.ipynb))**: tích hợp **AG-CMF + Logit Adjustment ($\tau = 1.0$, Menon et al., ICLR 2021)** trên cùng bộ embedding FP16 của **`R52`**.

---

## Kết quả Đã Chạy trên `R52` (FP16, 100 epochs, 3 seeds `42/43/44`)

| Cấu hình | Tham số | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline gốc `#15`** (`LLMEmbed`, cùng cache FP16) | 25.89M | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **Cải tiến: `AG-CMF + Logit Adjustment (τ=1)`** | 29.02M | **96.04% ± 0.13%** | **80.24%** | **61.09%** | **89.17%** | **92.60%** |
| **Chênh lệch ($\Delta$)** | — | **+2.82 pp** | **+30.39 pp** | **+61.09 pp** | **+20.63 pp** | **+2.26 pp** |

- **Đối chiếu bài báo gốc (LLMEmbed, ACL 2024, Table 2, `#15` trên A100 FP16):** `95.68%` Accuracy trên `R52` → bản cải tiến đạt **`96.04%`** (`+0.36 pp`, lưu ý khác phần cứng/giao thức).

---

## Cấu trúc Thư mục

```text
LLMEmbed/
├── README.md                                  # Tài liệu tổng quan dự án
├── LLMEmbed - Rethinking Lightweight ...pdf   # Bài báo gốc LLMEmbed (ACL 2024)
├── LLMEmbed-ACL2024/                          # Mã nguồn gốc 100% của nhóm tác giả (ACL 2024)
└── kaggle_experiment/                         # Mã nguồn & notebook chạy trên Kaggle
    ├── README.md                              # Hướng dẫn chạy trên Kaggle & CLI
    ├── requirements.txt                       # Thư viện phụ thuộc
    ├── llm2vec_r52.py                         # Script chạy nguyên bản LLM2Vec (COLM 2024) trên R52
    ├── llm2vec_r52.ipynb                      # Notebook Kaggle chạy LLM2Vec trên R52 (không cần HF_TOKEN)
    ├── llmembed_author_ohsumed.ipynb          # Notebook Kaggle chạy 100% LLMEmbed gốc trên Ohsumed
    ├── llmembed_plusplus.ipynb                # Notebook Kaggle chạy AG-CMF + Logit Adjustment
    ├── make_plusplus_notebook.py              # Script đóng gói notebook độc lập
    ├── llmembed/                              # Package Python (data, features, models, train, report, run)
    └── tests/test_experiments.py              # Unit tests
```

---

## Hướng dẫn Chạy Nhanh trên Kaggle (`GPU T4 ×2`, `Internet: On`)

1. **Chạy nguyên bản LLM2Vec (COLM 2024) trên `R52`:** tải [`kaggle_experiment/llm2vec_r52.ipynb`](kaggle_experiment/llm2vec_r52.ipynb) lên Kaggle và nhấn **Run All** *(không cần `HF_TOKEN`)*.
2. **Chạy lại 100% bài gốc LLMEmbed trên dữ liệu mới `Ohsumed`:** tải [`kaggle_experiment/llmembed_author_ohsumed.ipynb`](kaggle_experiment/llmembed_author_ohsumed.ipynb) lên Kaggle, thêm `HF_TOKEN` trong **Kaggle Secrets** và nhấn **Run All**.
3. **Chạy lại Baseline theo đúng code gốc của tác giả (`LLMEmbed-ACL2024/`):** xem hướng dẫn tại [`LLMEmbed-ACL2024/README.md`](LLMEmbed-ACL2024/README.md).

---

## Tài liệu Tham khảo

1. **Liu, C., et al. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* ACL 2024. [PDF](https://aclanthology.org/2024.acl-long.433.pdf)
2. **BehnamGhader, P., et al. (2024).** *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders.* COLM 2024. [arXiv:2404.05961](https://arxiv.org/abs/2404.05961)
3. **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR 2021. [arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
