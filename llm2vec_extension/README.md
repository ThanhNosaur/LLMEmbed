# Chạy LLM2Vec

Script [`run_llm2vec.py`](run_llm2vec.py) trích embedding bằng checkpoint có sẵn của tác giả LLM2Vec (`McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp` và LoRA `...-supervised`), sau đó huấn luyện LogisticRegression và bộ phân loại của LLMEmbed. Nhóm không huấn luyện lại LLM2Vec.

```bash
pip install -r llm2vec_extension/requirements.txt
python llm2vec_extension/run_llm2vec.py --dataset r52 --output outputs/llm2vec_r52
```

`--dataset` nhận `sst2`, `mr`, `agnews`, `r8` hoặc `r52`. Mọi tập dùng chung giới hạn mặc định của thư viện gốc: 400 token văn bản, 512 token cả prompt. Script tự dùng FP16 khi có GPU.

Trên Kaggle có thể chạy notebook [`llm2vec_kaggle.ipynb`](llm2vec_kaggle.ipynb) với GPU T4 x2.

Mỗi văn bản được thêm một câu hướng dẫn phía trước:

| Dữ liệu | Câu hướng dẫn |
| :--- | :--- |
| SST-2 | Classify the sentiment of the following movie review snippet as positive or negative: |
| MR | Classify the sentiment of the following movie review as positive or negative: |
| AGNews | Classify the topic of the following news article: |
| R8, R52 | Classify the Reuters news topic of the following document: |

Kết quả chạy lại nằm trong [`results/rerun/`](../results/rerun/) (file `llm2vec_<tập>_results.json`).

Script tự viết lại phần trích embedding thay vì gọi thư viện `llm2vec`. Nhóm đã so với thư viện gốc trên 300 văn bản R52: cosine giữa hai bản FP16 thấp nhất là 0.999998; so với bản BF16 mà tác giả dùng là 0.99981, ngang mức chênh giữa chính BF16 và FP16 của thư viện gốc. Nhóm dùng FP16 vì GPU T4 không hỗ trợ BF16 ở phần cứng (chạy BF16 chậm hơn khoảng 6 lần).
