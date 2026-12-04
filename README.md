# LLMEmbed (ACL 2024) & Mở rộng So sánh với LLM2Vec (COLM 2024)

Repository nghiên cứu, tái lập bài báo **LLMEmbed: Rethinking Lightweight LLM’s Genuine Function in Text Classification** (Liu et al., ACL 2024) và mở rộng đối chiếu trực tiếp với phương pháp **LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders** (BehnamGhader et al., COLM 2024) trên hai bộ dữ liệu phân loại văn bản đa lớp: **`R52`** (52 lớp tài chính — thuộc benchmark bài gốc) và **`Ohsumed`** (23 lớp y khoa — tập dữ liệu mới ngoài bài gốc).

---

## Cấu trúc Thư mục

```text
LLMEmbed/
├── README.md                                  # Tổng quan, sơ đồ 2 pipeline & bảng so sánh kết quả
├── LLMEmbed - Rethinking Lightweight ...pdf   # Bài báo gốc LLMEmbed (ACL 2024)
├── LLMEmbed-ACL2024/                          # Mã nguồn gốc 100% của bài báo LLMEmbed (ACL 2024)
│   ├── llama2_embedding/                      # Trích xuất 5 tầng cuối LLaMA-2-7B
│   ├── bert_embedding/                        # Trích xuất đặc trưng BERT-large
│   ├── roberta_embedding/                     # Trích xuất đặc trưng RoBERTa-large
│   ├── DownstreamModel.py                     # Kiến trúc hợp nhất gốc #15 (Cat+Co+Avg+Cat)
│   ├── MyDataset.py                           # Bộ nạp dữ liệu đặc trưng
│   ├── main.py                                # Điểm vào huấn luyện/đánh giá gốc
│   ├── model_op.py                            # Huấn luyện phân loại nhị phân
│   └── model_op_multi.py                      # Huấn luyện phân loại đa lớp
├── reproduction/                              # Code tái hiện (chạy lại) bài báo gốc trên Kaggle
│   ├── README.md                              # Hướng dẫn chạy tái hiện trên R52 & Ohsumed
│   ├── llmembed_reproduce_r52.ipynb           # Notebook tái hiện LLMEmbed gốc trên R52 (FP16)
│   └── llmembed_reproduce_ohsumed.ipynb       # Notebook tái hiện 100% protocol author trên Ohsumed
└── llm2vec_extension/                         # Code thực nghiệm mở rộng với LLM2Vec (COLM 2024)
    ├── README.md                              # Hướng dẫn chi tiết chạy thực nghiệm LLM2Vec
    ├── requirements.txt                       # Thư viện phụ thuộc
    ├── run_llm2vec.py                         # Script chính chạy LLM2Vec (R52 / Ohsumed)
    ├── llm2vec_r52.ipynb                      # Notebook Kaggle chạy LLM2Vec trên R52
    └── llm2vec_ohsumed.ipynb                  # Notebook Kaggle chạy LLM2Vec trên tập mới Ohsumed
```

---

## Kết quả Thực nghiệm (FP16, 100 epochs, 3 seeds `42/43/44`)

### 1. Tập dữ liệu gốc: `R52` (52 lớp tài chính, TextGCN split: `6.532` train / `2.568` test)

| Phương pháp | Bài báo nguồn | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LLM2Vec + LogisticRegression** | BehnamGhader et al., COLM 2024 *(chuẩn MTEB)* | 90.62% | 38.43% | 0.00% | 40.02% | 86.01% |
| **LLMEmbed gốc `#15`** *(tái lập FP16)* | Liu et al., ACL 2024 *(3 backbones)* | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| **LLM2Vec + MLP** *(3 seeds)* | BehnamGhader et al., COLM 2024 *(`Mistral-7B`)* | **95.73% ± 0.06%** | **76.64%** | **48.25%** | **90.99%** | **92.94%** |

- **Đối chiếu Table 2 bài gốc (LLMEmbed ACL 2024, `#15` trên A100 FP16):** `95.68%` Accuracy trên `R52`.
- **LLM2Vec + MLP (COLM 2024)** vượt **`+2.51 pp` Accuracy**, **`+26.79 pp` Macro-F1** và **`+48.25 pp` Rare F1** so với tái lập `LLMEmbed #15` cùng giao thức (`+0.05 pp` so với mốc Table 2 bài gốc), chỉ sử dụng **1 backbone `Mistral-7B` hai chiều** thay vì kết hợp 3 mô hình (`LLaMA-2` + `BERT` + `RoBERTa`).

### 2. Tập dữ liệu mới: `Ohsumed` (23 lớp y khoa, TextGCN split: `3.357` train / `4.043` test)

| Phương pháp | Bài báo nguồn | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LLMEmbed 100% gốc (`author`, seed 42)** | Liu et al., ACL 2024 *(nguyên bản code gốc)* | 43.26% | 12.65% | 0.00% | 0.00% | 18.18% |
| **LLM2Vec + LogisticRegression** | BehnamGhader et al., COLM 2024 *(chuẩn MTEB)* | 68.02% | 48.56% | 0.00% | 19.89% | 62.35% |
| **LLMEmbed `#15`** *(`controlled`, 3 seeds)* | Liu et al., ACL 2024 *(bỏ double-softmax)* | 69.83% ± 0.56% | 58.08% | 0.00% | 48.37% | 66.48% |
| **LLM2Vec + MLP** *(3 seeds)* | BehnamGhader et al., COLM 2024 *(`Mistral-7B`)* | **73.07% ± 0.14%** | **65.18%** | 0.00% | **61.89%** | **71.06%** |

- Trên tập y khoa mới **`Ohsumed`**, chạy nguyên bản code gốc `LLMEmbed` (`--protocol author`) chỉ đạt **`43.26%`** do `DownstreamModel.py` đặt `Softmax` ngay trước `CrossEntropyLoss` (gây triệt tiêu gradient trên bài toán 23 lớp lệch phân bố) cùng mean pooling gồm padding `1024` token.
- Sau khi sửa lỗi double-softmax (`controlled`), `LLMEmbed #15` đạt `69.83%`, và **LLM2Vec + MLP (COLM 2024)** tiếp tục dẫn đầu với **`73.07%` Accuracy** (`+3.24 pp` Accuracy và `+7.10 pp` Macro-F1 so với `LLMEmbed #15`).

---

## Sơ đồ 2 Pipeline So sánh

### 1. Bài báo gốc — LLMEmbed (Liu et al., ACL 2024, `#15`)

```mermaid
flowchart TD
    IN["Văn bản đầu vào (Raw Text)"]

    subgraph FROZEN["Trích xuất đặc trưng đóng băng (3 Backbones)"]
        L["LLaMA-2-7B: 5 tầng cuối (32, 31, 30, 29, 28) + Mean Pool -> 5 x 4096"]
        B["BERT-large: pooler_output -> 1024"]
        R["RoBERTa-large: token đầu -> 1024"]
    end

    IN --> L
    IN --> B
    IN --> R

    subgraph FUSION["Hợp nhất tĩnh #15: Cat + Co + Avg + Cat (25.89M params)"]
        C["Nén 5 tầng LLaMA: 5 x Linear(4096->1024) + ReLU + Dropout(0.5)"]
        S["Xếp chồng 7 vector: X (7 x 1024)"]
        CO["Tương quan: P = 2*sigmoid(sigma * X*X^T) - 1 -> 49 chiều"]
        AVG["Trung bình 5 tầng LLaMA gốc: a = Mean(L) -> 4096 chiều"]
        CAT["Ghép nối: Concat(P, a) -> 4145 chiều"]
    end

    L --> C
    L --> AVG
    C --> S
    B --> S
    R --> S
    S --> CO
    CO --> CAT
    AVG --> CAT

    subgraph HEAD["Phân loại"]
        MLP["MLP: 4145 -> 1024 -> 256 -> C"]
        LOSS["Cross-Entropy Loss -> y_hat"]
    end

    CAT --> MLP --> LOSS
```

### 2. Bài mở rộng — LLM2Vec (BehnamGhader et al., COLM 2024)

```mermaid
flowchart TD
    IN3["Văn bản đầu vào + Task Instruction"]

    subgraph CONVERT["Biến đổi Decoder LLM thành Text Encoder (chính chủ McGill-NLP)"]
        BI["1. Bật Bidirectional Attention (is_causal = False) trên Mistral-7B-Instruct-v2"]
        MNTP["2. Base MNTP: McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp"]
        SUP["3. Merge LoRA Supervised Contrastive: ...-mntp-supervised"]
    end

    IN3 --> BI --> MNTP --> SUP

    subgraph POOL3["Trích xuất Vector Biểu diễn (Frozen FP16, 1 Backbone)"]
        HID["Last Hidden State (max_length = 512) -> seq_len x 4096"]
        MEAN["Masked Mean Pooling theo token -> 4096 chiều"]
        NORM["L2 Normalization -> Vector câu e (4096 chiều)"]
    end

    SUP --> HID --> MEAN --> NORM

    subgraph CLF3["Phân loại trên R52 (52 lớp) & Ohsumed (23 lớp)"]
        LR["Nhánh A (Chuẩn MTEB): LogisticRegression"]
        MLP3["Nhánh B (Controlled 3 seeds): MLP 4096 -> 1024 -> 256 -> C"]
    end

    NORM --> LR
    NORM --> MLP3
```

---

## Hướng dẫn Chạy Nhanh

1. **Mã nguồn gốc của tác giả (`LLMEmbed-ACL2024/`):** xem hướng dẫn gốc tại [`LLMEmbed-ACL2024/README.md`](LLMEmbed-ACL2024/README.md).
2. **Chạy tái hiện bài báo gốc trên Kaggle (`reproduction/`):** tải [`reproduction/llmembed_reproduce_r52.ipynb`](reproduction/llmembed_reproduce_r52.ipynb) hoặc [`reproduction/llmembed_reproduce_ohsumed.ipynb`](reproduction/llmembed_reproduce_ohsumed.ipynb) lên Kaggle (**GPU T4 ×2**, **Internet: On**, bật Secret `HF_TOKEN`) và bấm **Save & Run All** (chi tiết xem [`reproduction/README.md`](reproduction/README.md)).
3. **Chạy phần mở rộng `LLM2Vec` (`llm2vec_extension/`):** tải [`llm2vec_extension/llm2vec_r52.ipynb`](llm2vec_extension/llm2vec_r52.ipynb) hoặc [`llm2vec_extension/llm2vec_ohsumed.ipynb`](llm2vec_extension/llm2vec_ohsumed.ipynb) lên Kaggle (**GPU T4 ×2**, **Internet: On**, không cần `HF_TOKEN`) và bấm **Run All** (chi tiết CLI xem [`llm2vec_extension/README.md`](llm2vec_extension/README.md)).

---

## Tài liệu Tham khảo

1. **Liu, C., et al. (2024).** *LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification.* Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024). [PDF](https://aclanthology.org/2024.acl-long.433.pdf)
2. **BehnamGhader, P., Adlakha, V., Mosbach, M., Bahdanau, D., Chapados, N., & Reddy, S. (2024).** *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders.* Conference on Language Modeling (COLM 2024). [arXiv:2404.05961](https://arxiv.org/abs/2404.05961)
