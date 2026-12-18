# Tái hiện LLMEmbed (ACL 2024) và so sánh với LLM2Vec

Đồ án môn **CS221 - Xử lý Ngôn ngữ Tự nhiên**, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM.
Giảng viên hướng dẫn: TS. Nguyễn Thị Quý.

**Nhóm 4**

| MSSV | Họ và tên |
| :--- | :--- |
| 24521617 | Đặng Tuấn Thanh |
| 24520979 | Huỳnh Hữu Lộc |
| 24522030 | Đặng Hoàng Long Vũ |
| 24522008 | Đỗ Phú Vinh |

**Tài nguyên**

| | Liên kết |
| :--- | :--- |
| Repository của nhóm | <https://github.com/ThanhNosaur/LLMEmbed> |
| Bài báo LLMEmbed | [ACL Anthology](https://aclanthology.org/2024.acl-long.433/) |
| Code gốc LLMEmbed | [ChunLiu-cs/LLMEmbed-ACL2024](https://github.com/ChunLiu-cs/LLMEmbed-ACL2024) (commit `996c2c9`) |
| Bài báo và code LLM2Vec | [arXiv 2404.05961](https://arxiv.org/abs/2404.05961) · [McGill-NLP/llm2vec](https://github.com/McGill-NLP/llm2vec) |

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Kết quả tái hiện LLMEmbed](#3-kết-quả-tái-hiện-llmembed)
4. [Thực nghiệm mở rộng: so sánh với LLM2Vec](#4-thực-nghiệm-mở-rộng-so-sánh-với-llm2vec)
5. [Kiểm chứng nhanh kết quả](#5-kiểm-chứng-nhanh-kết-quả)
6. [Dữ liệu](#6-dữ-liệu)
7. [Cài đặt và chạy lại](#7-cài-đặt-và-chạy-lại)
8. [Tài liệu tham khảo](#8-tài-liệu-tham-khảo)

## 1. Giới thiệu

Đồ án gồm hai phần:

1. **Tái hiện:** chạy lại LLMEmbed (Liu et al., ACL 2024) bằng code của tác giả trên 5 bộ dữ liệu của bài báo: SST-2, MR, AGNews, R8, R52. Nhóm không đề xuất cải tiến nào cho LLMEmbed.
2. **Mở rộng:** chạy LLM2Vec (BehnamGhader et al., COLM 2024) trên cùng 5 bộ dữ liệu để so sánh. Nhóm dùng checkpoint có sẵn của tác giả LLM2Vec và chỉ huấn luyện bộ phân loại phía sau.

## 2. Cấu trúc thư mục

```text
LLMEmbed/
├── README.md
├── LLMEmbed-ACL2024/          code gốc của tác giả, không chỉnh sửa
├── reproduction/              tái hiện LLMEmbed
│   ├── run_llmembed.py        script gọi thẳng các hàm trong code gốc
│   └── llmembed_kaggle.ipynb  notebook chạy trên Kaggle
├── llm2vec_extension/         thực nghiệm mở rộng LLM2Vec
│   ├── run_llm2vec.py
│   ├── llm2vec_kaggle.ipynb
│   └── requirements.txt
└── results/
    ├── rerun/                 kết quả từng seed: {llmembed,llm2vec}_<dataset>_results.json
    └── figures/               biểu đồ và script vẽ biểu đồ
```

## 3. Kết quả tái hiện LLMEmbed

Accuracy (%) trên tập test, metric duy nhất bài báo báo cáo. Trung bình ± độ lệch chuẩn của 3 seed (42, 43, 44), chạy FP16 trên Kaggle (2 GPU T4) bằng code tác giả. Cột "Bài báo" là hàng Cat + Co + Avg + Cat trong Bảng 2 của bài báo. File kết quả của từng tập nằm trong [`results/rerun/`](results/rerun/).

| Dữ liệu | Bài báo | LLMEmbed (nhóm chạy lại) | Chênh lệch |
| :--- | :---: | :---: | :---: |
| SST-2 | 95.76 | [94.15 ± 0.40](results/rerun/llmembed_sst2_results.json) | -1.61 |
| MR | 95.49 | [95.19 ± 0.40](results/rerun/llmembed_mr_results.json) | -0.30 |
| AGNews | 95.83 | [95.01 ± 0.13](results/rerun/llmembed_agnews_results.json) | -0.82 |
| R8 | 98.22 | [96.97 ± 0.18](results/rerun/llmembed_r8_results.json) | -1.25 |
| R52 | 95.68 | [95.81 ± 0.21](results/rerun/llmembed_r52_results.json) | +0.13 |
| Trung bình | 96.20 | 95.43 | -0.77 |

### 3.1. Bản chạy của nhóm so với code tác giả

Thư mục [`LLMEmbed-ACL2024/`](LLMEmbed-ACL2024/) là code gốc, lấy từ [ChunLiu-cs/LLMEmbed-ACL2024](https://github.com/ChunLiu-cs/LLMEmbed-ACL2024) (commit `996c2c9`), không chỉnh sửa. Script [`reproduction/run_llmembed.py`](reproduction/run_llmembed.py) nạp và gọi thẳng các hàm trong code gốc: trích embedding (`rep_extract`), đọc dữ liệu (`MyDataset`), mô hình (`DownstreamModel`) và vòng huấn luyện (`Train`, `Train_multi`).

Giống tác giả ở cả 5 tập:

- LLaMA-2-7B bản chat, FP16, lấy trung bình mọi token kể cả token đệm `[PAD]`, 5 tầng cuối.
- BERT-large (pooler) và RoBERTa-large (token đầu), cắt ở 512 token.
- Độ dài cắt của LLaMA-2: SST-2 128, AGNews 256, R8 và R52 1024, MR 3000 (train) và 1500 (test).
- Bộ phân loại: softmax rồi CrossEntropyLoss, Adam, learning rate 1e-4, batch 1024, 100 epochs, không tách validation, lấy model ở epoch cuối.

Những gì nhóm phải thay đổi hoặc tự chọn:

| | Code tác giả | Nhóm |
| :--- | :--- | :--- |
| Nguồn model, dữ liệu | đường dẫn trên máy tác giả | Hugging Face. LLaMA-2 lấy từ `NousResearch/Llama-2-7b-chat-hf`, trùng SHA-256 với bản của Meta |
| Batch khi trích embedding | 3 đến 90 tùy tập | nhỏ hơn để vừa GPU T4, không đổi embedding |
| KV cache của LLaMA-2 | bật | tắt để MR vừa bộ nhớ, chỉ dùng khi sinh văn bản nên không đổi embedding |
| σ | tham số nhập vào, bài báo chỉ nêu khoảng 0.1 đến 0.5 | 0.1 |
| Seed | không công bố | 42, 43, 44 |
| Cách chia MR 40.000/10.000 | không công bố | chia lại IMDb theo lớp, seed 42 |

Nhóm đã so lại từng phần với code gốc. Trên mô hình nhỏ, embedding từ script của nhóm và từ `rep_extract` gốc trùng nhau tuyệt đối. Tokenizer của bản NousResearch và bản Meta cho cùng kết quả trên 22.100 văn bản. Độ dài văn bản tối đa của R8, R52 và AGNews khớp số trong bài báo (964, 1039 và 177 từ).

### 3.2. Vì sao kết quả lệch so với bài báo

**SST-2, MR, AGNews, R8 (lệch 0.3 đến 1.6 điểm).** Tác giả không công bố σ, seed và cách chia MR, nên không khớp hoàn toàn được. Tập test SST-2 chỉ có 872 câu, 1.61 điểm tương ứng 14 câu. Kết quả R52 (+0.13 điểm) khớp với bài báo.

## 4. Thực nghiệm mở rộng: so sánh với LLM2Vec

LLMEmbed ghép embedding từ LLaMA-2-7B, BERT-large và RoBERTa-large. LLM2Vec chỉ dùng Mistral-7B đã được tác giả chuyển sang attention hai chiều và huấn luyện thêm để sinh embedding. Nhóm dùng checkpoint có sẵn (MNTP và supervised), FP16, câu hướng dẫn theo từng tập, và huấn luyện hai bộ phân loại trên cùng embedding:

- **Bộ phân loại của LLMEmbed:** phần fc1 đến fc3 của `DownstreamModel`, huấn luyện giống hệt LLMEmbed (softmax rồi CrossEntropyLoss, Adam, batch 1024, 100 epochs, epoch cuối), 3 seed. Đây là phép so sánh chính vì hai phương pháp chỉ khác nhau ở embedding.
- **LogisticRegression (LR):** theo ví dụ phân loại của tác giả LLM2Vec. LR không phụ thuộc seed nên chỉ có một số.

| Dữ liệu | LLMEmbed (nhóm chạy lại) | LLM2Vec + bộ phân loại LLMEmbed | Chênh lệch | LLM2Vec + LR |
| :--- | :---: | :---: | :---: | :---: |
| SST-2 | 94.15 ± 0.40 | [95.64 ± 0.20](results/rerun/llm2vec_sst2_results.json) | +1.49 | 94.27 |
| MR | 95.19 ± 0.40 | [95.88 ± 0.03](results/rerun/llm2vec_mr_results.json) | +0.69 | 93.98 |
| AGNews | 95.01 ± 0.13 | [93.90 ± 0.13](results/rerun/llm2vec_agnews_results.json) | -1.11 | 92.92 |
| R8 | 96.97 ± 0.18 | [98.08 ± 0.12](results/rerun/llm2vec_r8_results.json) | +1.11 | 97.67 |
| R52 | 95.81 ± 0.21 | [91.16 ± 0.17](results/rerun/llm2vec_r52_results.json) | -4.65 | 95.56 |
| Trung bình | 95.43 | 94.93 | -0.50 | 94.88 |

![Accuracy trên 5 bộ dữ liệu](results/figures/chart_5datasets_overview.png)

Biểu đồ vẽ bằng [`results/figures/make_charts.py`](results/figures/make_charts.py).

Với cùng bộ phân loại, LLM2Vec cao hơn LLMEmbed ở SST-2, MR và R8, thấp hơn ở AGNews và R52 (-4.65 điểm; tính trung bình 2 seed không bị sụp là 43 và 44 với 91.04% và 91.28%, bỏ seed 42 bị sụp ở 42.17%). Với LR, LLM2Vec đạt 95.56% trên R52, gần số LLMEmbed báo cáo trong bài báo (95.68%).

Những điểm khác giữa hai phương pháp ngoài embedding:

- LLM2Vec dùng giới hạn mặc định của thư viện gốc: 400 token văn bản, 512 token cả câu hướng dẫn. LLMEmbed đọc được nhiều hơn ở R8, R52 (1024 token) và MR (3000 token khi train, 1500 khi test).
- Tác giả LLM2Vec không có câu hướng dẫn cho SST-2, AGNews, R8 và R52, nên nhóm tự viết. Với MR (IMDb), tác giả có câu "Classify the sentiment expressed in the given movie review text from the IMDB dataset:", còn nhóm dùng câu tự viết (xem [`llm2vec_extension/README.md`](llm2vec_extension/README.md)).
- Tác giả LLM2Vec dùng BF16, nhóm dùng FP16 vì GPU T4 không hỗ trợ BF16. Nhóm đã so trên 300 văn bản R52: embedding của nhóm và của thư viện `llm2vec` gốc có cosine thấp nhất 0.99981 so với bản BF16, và 0.999998 so với bản FP16.

## 5. Kiểm chứng nhanh kết quả

Không cần GPU. Ngay sau khi `git clone`, lệnh sau đọc các file trong [`results/rerun/`](results/rerun/) và in lại accuracy trung bình ± độ lệch chuẩn của hai bảng ở mục 3 và 4:

```bash
python -c "
import json, glob, statistics as st
for p in sorted(glob.glob('results/rerun/*_results.json')):
    d = json.load(open(p))
    acc = [r['accuracy'] * 100 for r in d.get('runs') or d['llmembed_head_runs']]
    lr = d.get('logistic_regression', {}).get('accuracy')
    print(f'{p:45s} {st.mean(acc):6.2f} +- {st.stdev(acc):.2f}' + (f'   LR {lr*100:.2f}' if lr else ''))
"
```

## 6. Dữ liệu

Script tự tải dữ liệu khi chạy, không cần tải tay: SST-2, MR, AGNews từ Hugging Face; R8, R52 từ repo [TextGCN](https://github.com/yao8839836/text_gcn).

| Dữ liệu | Train | Test | Số lớp | Nguồn |
| :--- | ---: | ---: | ---: | :--- |
| SST-2 | 67.349 | 872 | 2 | `stanfordnlp/sst2`, test trên tập validation |
| MR | 40.000 | 10.000 | 2 | `stanfordnlp/imdb`, chia lại với seed 42 |
| AGNews | 120.000 | 7.600 | 4 | `fancyzhx/ag_news` |
| R8 | 5.485 | 2.189 | 8 | TextGCN |
| R52 | 6.532 | 2.568 | 52 | TextGCN |

## 7. Cài đặt và chạy lại

### 7.1. Yêu cầu

- Python 3.10 hoặc 3.11.
- GPU NVIDIA từ 16 GB VRAM. Nhóm chạy trên Kaggle với 2 GPU T4.
- Bước trích embedding LLaMA-2 của MR dài hơn một phiên Kaggle, cần chia thành nhiều phiên (xem mục 7.3).

### 7.2. Cài đặt

```bash
git clone https://github.com/ThanhNosaur/LLMEmbed.git
cd LLMEmbed
pip install -r llm2vec_extension/requirements.txt
```

### 7.3. Chạy LLMEmbed

Cách nhóm đã dùng: tải [`reproduction/llmembed_kaggle.ipynb`](reproduction/llmembed_kaggle.ipynb) lên Kaggle, chọn GPU T4 x2, bật Internet, chọn tập dữ liệu rồi chạy toàn bộ. Cách tiếp tục khi hết phiên Kaggle (`RESUME`, `PART`) xem trong [`reproduction/README.md`](reproduction/README.md).

Chạy trực tiếp bằng dòng lệnh:

```bash
python reproduction/run_llmembed.py --dataset r8 --output outputs/llmembed_r8 \
  --llama NousResearch/Llama-2-7b-chat-hf
```

`--dataset` nhận `sst2`, `mr`, `agnews`, `r8` hoặc `r52`. Mặc định chạy 3 seed (42, 43, 44), 100 epochs, σ = 0.1.

### 7.4. Chạy LLM2Vec

Dùng [`llm2vec_extension/llm2vec_kaggle.ipynb`](llm2vec_extension/llm2vec_kaggle.ipynb) trên Kaggle, hoặc chạy trực tiếp:

```bash
for ds in sst2 mr agnews r8 r52; do
  python llm2vec_extension/run_llm2vec.py --dataset "$ds" --output "outputs/llm2vec_${ds}"
done
```

Kết quả mỗi lần chạy được ghi vào thư mục `--output`. Các file trong `results/rerun/` là kết quả nhóm báo cáo ở mục 3 và 4.

## 8. Tài liệu tham khảo

1. Liu et al. (2024). [LLMEmbed: Rethinking Lightweight LLM's Genuine Function in Text Classification](https://aclanthology.org/2024.acl-long.433/). ACL 2024. [Code](https://github.com/ChunLiu-cs/LLMEmbed-ACL2024).
2. BehnamGhader et al. (2024). [LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders](https://arxiv.org/abs/2404.05961). COLM 2024. [Code](https://github.com/McGill-NLP/llm2vec).
3. Touvron et al. (2023). [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288).
4. Jiang et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825).
5. Devlin et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805). NAACL 2019.
6. Liu et al. (2019). [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692).
