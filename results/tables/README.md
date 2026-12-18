## 📊 Results

### Baseline architecture comparison

| Metric | ResNet-50 | DenseNet-121 | GoogLeNet |
|---|---:|---:|---:|
| Test Accuracy | **0.8992** | 0.8600 | 0.8233 |
| Macro Precision | **0.9054** | 0.8792 | 0.8357 |
| Macro Recall | **0.8991** | 0.8598 | 0.8236 |
| Macro F1 | **0.8984** | 0.8558 | 0.8160 |
| Weighted F1 | **0.8983** | 0.8558 | 0.8160 |
| Training time (s) | 350.26 | 346.70 | 306.73 |
| Inference latency (ms/image) | 10.72 | 21.49 | 12.45 |
| Throughput (images/s) | 289.90 | 316.89 | 499.04 |

### ResNet-50: before vs. after fine-tuning

| Metric | Frozen baseline | Full fine-tuning |
|---|---:|---:|
| Test Accuracy | 0.8992 | **0.9817** |
| Macro Precision | 0.9054 | **0.9829** |
| Macro Recall | 0.8991 | **0.9817** |
| Macro F1 | 0.8984 | **0.9817** |
| Weighted F1 | 0.8983 | **0.9816** |
| Single-image latency (ms/image) | 10.72 | 13.07 |
| Batch throughput (images/s) | 289.90 | 291.52 |

Partial fine-tuning reached a best validation Macro-F1 of **0.9800**; full fine-tuning reached **0.9942**. The final test Macro-F1 improvement over the frozen baseline was **8.33 percentage points**. Full fine-tuning increased single-image latency by approximately 22%, while measured batch throughput remained nearly unchanged.

**Interpretation:** fine-tuning substantially improved classification on this experimental split. This does not establish equivalent performance on the untouched official test set or under corrupted and real-world conditions.
