# Chạy lại LLMEmbed

[`run_llmembed.py`](run_llmembed.py) nạp trực tiếp các hàm trích embedding, mô hình và vòng huấn luyện trong [`LLMEmbed-ACL2024/`](../LLMEmbed-ACL2024/). Những gì thay đổi so với code tác giả:

- Model và dữ liệu tải từ Hugging Face thay vì đường dẫn trên máy tác giả.
- Batch khi trích embedding nhỏ hơn để vừa GPU T4, dữ liệu chia cho 2 GPU. Cách tính embedding không đổi.
- Tắt KV cache của LLaMA-2 để MR (3000 token) vừa bộ nhớ T4. Cache chỉ dùng khi sinh văn bản nên embedding không đổi.
- Chạy 3 seed.
- Riêng MR: cách chia train/test do nhóm tự chia vì bài báo không công bố. Precision và độ dài vẫn giống tác giả (FP16, 3000 token cho train và 1500 cho test).

Để chạy trên Kaggle, dùng [`llmembed_kaggle.ipynb`](llmembed_kaggle.ipynb) với GPU T4 x2. Notebook tải LLaMA-2 từ `NousResearch/Llama-2-7b-chat-hf`, có file trọng số trùng SHA-256 với `meta-llama/Llama-2-7b-chat-hf` và không cần token. Script ngừng trích embedding sau 10.5 giờ và giữ lại phần đã xong. Phiên sau gắn output đó vào Input và điền `RESUME` để chạy tiếp. MR dài hơn một phiên Kaggle, có thể đặt `PART` để chia thành nhiều phần rồi gộp lại bằng `RESUME`.
