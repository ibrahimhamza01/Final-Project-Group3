# Attributions and External Resources

WildQuest builds on the following datasets, pretrained models, and open-source libraries. Preserve these attributions in derivative work and final submissions.

## Dataset

- **iNaturalist Open Dataset (October 27, 2026 Snapshot)**
  - Source: [iNaturalist Open Data on AWS](https://registry.opendata.aws/inaturalist-open-data/)
  - Usage: 25,000 licensed photographs across 25 regional wildlife species in Washington, D.C., Maryland, and Northern Virginia.
  - Licensing: Individual photographs carry Creative Commons licenses (including CC-BY variants) recorded per item in `Code/configs/dataset_manifest.csv`. Redistribution of CC-BY photographs requires preserving photo-level author and license attribution.

## Pretrained Models & Runtimes

- **EfficientNet-B0 (Torchvision)**
  - Source: [torchvision.models](https://pytorch.org/vision/stable/models/efficientnet.html)
  - Usage: ImageNet-pretrained backbone fine-tuned on the 25-class WildQuest dataset.
- **MegaDetector V6 (`MDV6-yolov10-e`) & SPARROW-Engine**
  - Source: [Microsoft MegaDetector](https://github.com/agentmorris/MegaDetector) / [SPARROW-Engine](https://github.com/microsoft/SPARROW-Engine)
  - Usage: Animal bounding-box detection and crop generation via ONNX Runtime.

## Core Libraries

- **PyTorch & Torchvision** — Model training, transforms, and inference.
- **ONNX Runtime** — Cross-platform CPU/GPU execution for MegaDetector.
- **Pillow (PIL)** — Image decoding, EXIF orientation handling, and drawing.
- **Pandas & Matplotlib** — Dataset auditing, evaluation metrics, and confusion matrix plots.
- **Streamlit** — Interactive web UI for photo upload, collection, and XP history.
