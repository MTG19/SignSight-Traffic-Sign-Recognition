# Experimental Methodology

## Dataset
The project uses the clean train and test splits from `tanganke/gtsrb`, pools them, selects 186 images per class with seed 42, and applies a stratified 70/15/15 split. This creates a balanced experimental subset, not the untouched official test benchmark.

## Preprocessing
Images are converted to RGB, resized to 224×224, converted to tensors, and normalized with ImageNet statistics. Training augmentation uses ±10° random rotation and moderate brightness, contrast, and saturation jitter. No horizontal flip is used.

## Models
ImageNet-pretrained ResNet-50, DenseNet-121, and GoogLeNet are compared with frozen backbones and trained 43-class heads. The model with the strongest validation Macro-F1 is selected.

## Fine-tuning
ResNet-50 is partially fine-tuned by unfreezing `layer4` and the classifier, then fully fine-tuned. Backbone and head learning rates are 1e-4 and 1e-3, respectively. Early stopping monitors validation Macro-F1.

## Evaluation
Accuracy, macro precision/recall/F1, weighted precision/recall/F1, training time, single-image latency, and batch throughput are reported. Confusion matrices and Grad-CAM visualizations support error analysis.
