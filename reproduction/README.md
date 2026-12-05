# Tái hiện (Reproduction) Bài báo gốc LLMEmbed (ACL 2024)

Thư mục này chứa notebook tự chứa (standalone, chạy trực tiếp trên Kaggle `GPU T4 ×2`) dùng để tái hiện bài báo gốc **LLMEmbed** (`#15 Cat+Co+Avg+Cat`, `LLaMA-2-7B` + `BERT-large` + `RoBERTa-large`, **FP16**, **100 epochs**) trên tập dữ liệu **`R52`** (52 lớp tài chính, TextGCN split):

- [`llmembed_reproduce_r52.ipynb`](llmembed_reproduce_r52.ipynb)

## Cách chạy trên Kaggle
1. Tải notebook lên Kaggle, bật **GPU T4 ×2** và **Internet: On**.
2. Thêm biến `HF_TOKEN` (có quyền đọc `meta-llama/Llama-2-7b-hf` / `Llama-2-7b-chat-hf`) vào **Add-ons → Secrets** và tick bật cho notebook.
3. Nhấn **Save & Run All**.
