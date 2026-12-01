# Kaggle Experiment Results — `R52` FP16 (Reproduction + Logit Adjustment)

This directory contains **only** the `R52` FP16 controlled study: reproducing the original **LLMEmbed (ACL 2024)** fusion heads (`#11`, `#15`) and integrating **Logit Adjustment (`τ=1.0`, Menon et al., ICLR 2021)** on the **exact same pre-extracted FP16 embeddings**. All earlier multi-dataset runs remain preserved in git history (`fc5063c`, `f83d2b7`).

## R52 Controlled Comparison on Identical FP16 Embeddings (100 epochs, seeds `42/43/44`)

- **Manifests**: [Reproduction & CE/Weighted controls (`r52_full_fp16_controls_v2`)](r52_full_fp16_controls_v2/run_manifest.json) · [Logit Adjustment controls (`r52_full_fp16_la_v1`)](r52_full_fp16_la_v1/run_manifest.json)
- **Protocol**: Same 9 FP16 caches (`LLaMA-2-7B` layers `16/20/24/28/32` + `BERT-large` + `RoBERTa-large`), same TextGCN `train/val/test` split (`6,532` train source / `2,568` test, 52 classes), 100 epochs, seeds `42/43/44`, checkpoint selected by `val_accuracy`.
- **Frequency buckets** (pre-registered by training-split class count): `Rare (<10)`, `Medium (10–49)`, `Frequent (>=50)`.

| Experiment | Params | Accuracy | Macro-F1 | Rare F1 (`<10`) | Medium F1 (`10–49`) | Frequent F1 (`>=50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp4_ctrl_avgcat` (LLMEmbed #11 `Avg+Cat`) | 6.96M | 91.91% ± 0.08% | 42.54% | 0.00% | 52.75% | 87.62% |
| `exp3` (LLMEmbed Baseline `#15`) | 25.89M | 93.22% ± 0.04% | 49.85% | 0.00% | 68.54% | 90.34% |
| `exp4_ctrl_weighted` (`#15` + Class-Weighted Loss) | 25.89M | 91.43% ± 0.38% | 74.09% | 54.35% | 83.41% | 86.61% |
| `exp4_ctrl_mlp` (Matched MLP + CE) | 29.02M | 95.56% ± 0.04% | 72.77% | 39.09% | 89.59% | 92.47% |
| `exp4` (AG-CMF + CE) | 29.02M | 95.81% ± 0.21% | 76.94% | 50.72% | **90.43%** | 91.53% |
| `exp4_ctrl_mlp_la` (Matched MLP + LA `τ=1`, ICLR 2021) | 29.02M | 95.99% ± 0.17% | 79.08% | 58.27% | 88.54% | **92.96%** |
| **`exp4_la` (AG-CMF + LA `τ=1`, ICLR 2021)** | 29.02M | **96.04%** ± 0.13% | **80.24%** | **61.09%** | 89.17% | 92.60% |

> **Reference (Original LLMEmbed, ACL 2024 Table 2, `#15` on A100 FP16)**: `95.68%` Accuracy on R52 (different hardware/protocol/split; reported for reference only).
