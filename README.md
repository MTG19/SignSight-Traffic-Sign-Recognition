<div align="center">

# SignSight
### Transfer Learning, Fine-Tuning & Explainability for Traffic Sign Recognition

**A comparative deep-learning study on the German Traffic Sign Recognition Benchmark (GTSRB).**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-TorchVision-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-GTSRB-236B78)
![Classes](https://img.shields.io/badge/Classes-43-64748b)

[Overview](#-overview) · [Results](#-results) · [Visuals](#-visual-results) · [Reproduce](#-reproduce-the-experiments) · [Structure](#-repository-structure)

</div>

---

## 🚦 Overview

**SignSight** explores how pretrained convolutional neural networks can recognize fine-grained traffic sign categories, and how task-specific fine-tuning changes both predictive performance and visual explanations.

The project compares three ImageNet-pretrained architectures—**ResNet-50, DenseNet-121, and GoogLeNet (Inception)**—using a frozen-backbone feature-extraction setup. The strongest baseline, ResNet-50, is then adapted through partial and full fine-tuning. Model behaviour is examined with classification metrics, learning curves, a confusion matrix, and Grad-CAM.

### Project pipeline

<p align="center"><img src="results/figures/project_pipeline.svg" alt="SignSight project pipeline" width="100%"></p>

### Key findings

- **43 traffic sign classes** and a balanced experimental subset of **7,998 images**.
- ResNet-50 was the strongest feature-extraction baseline: **89.92% test accuracy** and **0.8984 test Macro-F1**.
- Full fine-tuning raised ResNet-50 test accuracy to **98.17%** and test Macro-F1 to **0.9817**.
- Grad-CAM provides a qualitative view of which image regions influence predictions.

> Results are reported from the saved notebook execution. Re-run the notebook in your own environment to reproduce timings and verify hardware-dependent measurements.

## 🎯 Problem & objectives

Traffic sign recognition supports intelligent transportation systems and driver-assistance applications. Real-world images vary in scale, lighting, orientation, and visibility; many categories also differ only in small symbols, digits, or border details.

This project aims to:
1. Build a balanced and stratified GTSRB experimental subset.
2. Compare three pretrained CNN architectures under a consistent transfer-learning setup.
3. Select the best baseline using validation Macro-F1.
4. Measure the effect of partial and full fine-tuning.
5. Evaluate predictive quality and inference performance.
6. Inspect model responses using Grad-CAM.

## 🗂 Dataset

- **Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)
- **Hugging Face source:** [`tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb)
- **Classes:** 43
- **Clean source splits:** train and test only; corrupted variants are excluded.
- **Balanced subset:** 186 images per class, 7,998 images total.
- **Split:** stratified 70% / 15% / 15%.

| Split | Images | Share |
|---|---:|---:|
| Train | 5,598 | 70% |
| Validation | 1,200 | 15% |
| Test | 1,200 | 15% |
| **Total** | **7,998** | **100%** |

The notebook pools the permitted clean train and test splits before balanced sampling and then creates the stratified partitions. The resulting test partition is therefore the project's held-out subset, not the untouched official GTSRB test split. This distinction matters when comparing results with external benchmarks.

## 🧠 Methodology

### Preprocessing

- Convert images to RGB and resize to **224 × 224**.
- Convert images to tensors and apply ImageNet channel normalization.
- Apply training-only random rotation (±10°) and moderate brightness, contrast, and saturation jitter.
- Do not apply horizontal flipping because mirrored traffic signs may be semantically invalid.
- Keep validation and test transformations deterministic.

### Models

| Architecture | Core idea | Role |
|---|---|---|
| ResNet-50 | Residual/skip connections | Transfer-learning baseline and selected fine-tuning model |
| DenseNet-121 | Dense feature reuse across layers | Transfer-learning baseline |
| GoogLeNet | Multi-scale Inception modules | Transfer-learning baseline |

All models use ImageNet-pretrained TorchVision weights and a 43-class task-specific classification head. In the baseline stage, the backbone is frozen and the classification head is trained.

### Fine-tuning

ResNet-50 was selected using validation Macro-F1. The final convolutional stage and classifier were first unfrozen (partial fine-tuning), followed by full-network fine-tuning. The backbone learning rate was lower than the classifier learning rate, and early stopping used validation Macro-F1.

### Evaluation

The notebook reports accuracy, macro precision/recall/F1, and weighted precision/recall/F1. It also measures training duration, single-image latency, and batch throughput. Grad-CAM is used for qualitative interpretability.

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

## 🖼 Visual results

### Dataset and class balance

<p align="center"><img src="results/figures/class_distribution_balanced.png" width="90%" alt="Balanced class distribution"></p>
<p align="center"><img src="results/figures/dataset_samples.png" width="90%" alt="Traffic sign sample images"></p>

### Baseline learning behaviour

<p align="center"><img src="results/figures/resnet50_learning_curves.png" width="90%" alt="ResNet-50 learning curves"></p>
<p align="center"><img src="results/figures/densenet121_learning_curves.png" width="90%" alt="DenseNet-121 learning curves"></p>
<p align="center"><img src="results/figures/googlenet_learning_curves.png" width="90%" alt="GoogLeNet learning curves"></p>

### Fine-tuning, errors, and explainability

<p align="center"><img src="results/figures/fine_tuning_learning_curves.png" width="90%" alt="Fine-tuning learning curves"></p>
<p align="center"><img src="results/figures/fine_tuned_confusion_matrix.png" width="90%" alt="Fine-tuned ResNet-50 confusion matrix"></p>
<p align="center"><img src="results/figures/gradcam_comparison.png" width="90%" alt="Grad-CAM comparison"></p>

## ⚙️ Reproduce the experiments

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/SignSight-Traffic-Sign-Recognition.git
cd SignSight-Traffic-Sign-Recognition
```

### 2. Create an environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

Open `notebooks/SignSight_GTSRB_Experiments.ipynb` in Jupyter or upload it to Google Colab. Run cells from top to bottom. The notebook downloads the dataset and ImageNet pretrained weights when required. A CUDA-enabled GPU is recommended; CPU execution may be considerably slower.

The saved notebook outputs document one completed run. Re-execution may produce slightly different timings and, depending on software/hardware and nondeterministic kernels, small metric variations.

## 📁 Repository structure

```text
SignSight-Traffic-Sign-Recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── CITATION.cff
├── notebooks/
│   └── SignSight_GTSRB_Experiments.ipynb
├── configs/
│   └── experiment_config.json
├── docs/
│   ├── methodology.md
│   └── scientific_paper_draft.md
├── results/
│   ├── figures/
│   ├── tables/
│   └── reports/
└── checkpoints/
    └── .gitkeep
```

The notebook is the primary implementation and source of experimental outputs. Separate `src/` modules are intentionally not included to avoid duplicating notebook code without a tested modular implementation.

## ⚠️ Limitations

- The experiment uses a balanced subset pooled from the clean source train and test splits; it is not a benchmark run on the untouched official test set.
- Evaluation is performed on clean images; robustness to corrupted images, blur, weather, and domain shift remains untested.
- Grad-CAM is qualitative and does not prove causal model reasoning or precise localization.
- Runtime and throughput depend on hardware, drivers, batch size, and software versions.
- The reported validation score is not a substitute for independent external evaluation.

## 👥 Authors & contributions

- **Eman Emad (20230619):** Tasks 1–2 — dataset preparation, preprocessing, and baseline transfer-learning experiments.
- **Menna Talla Gamal (20230421):** Tasks 3–4 — fine-tuning and Grad-CAM experiments (update if the team's official task allocation differs).
- **Eman Emad & Menna Talla Gamal:** Tasks 5–6 — scientific discussion and paper preparation.

> Add the third team member's name, ID, and actual contribution before publishing if the project team has three members.

## 📚 References

1. J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, “The German Traffic Sign Recognition Benchmark: A multi-class classification competition,” *IJCNN*, 2011.
2. T. Tanganke, [GTSRB dataset on Hugging Face](https://huggingface.co/datasets/tanganke/gtsrb).
3. K. He et al., “Deep Residual Learning for Image Recognition,” *CVPR*, 2016.
4. G. Huang et al., “Densely Connected Convolutional Networks,” *CVPR*, 2017.
5. C. Szegedy et al., “Going Deeper with Convolutions,” *CVPR*, 2015.
6. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” *ICCV*, 2017.

---

<div align="center">

**SignSight — Seeing the Sign. Understanding the Signal.**

</div>
