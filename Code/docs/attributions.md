# Attributions and External Resources

## Wildlife photographs

WildQuest uses 25,000 photos from the October 27, 2026 iNaturalist Open Dataset snapshot. The frozen manifest records each photo's source URL, photo ID, observer ID, and license. Preserve the applicable item-level attribution and license when reproducing examples in the app, figures, or submissions. [iNaturalist Licensed Observation Images](https://registry.opendata.aws/inaturalist-open-data/) · [Frozen manifest](../configs/dataset_manifest.csv)

## Models and inference

| Resource | Usage and attribution |
|---|---|
| EfficientNet-B0 | The classifier uses Torchvision's ImageNet-pretrained EfficientNet-B0 backbone and fine-tunes it on the WildQuest classes. Refer separately to the pretrained weights and ImageNet information when redistributing related material. [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html) · [Torchvision weights documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html) |
| MegaDetector V6 | The Microsoft AI for Good Lab detector supplies animal boxes. The MegaDetector source repository uses MIT. The deployed `MDV6-yolov10-e` weights are listed as AGPL-3.0. [Source license](https://github.com/microsoft/MegaDetector/blob/main/LICENSE) · [Model variant licenses](https://microsoft.github.io/MegaDetector/model_zoo/) · [SPARROW Model Zoo archive](https://zenodo.org/records/23992557) |
| SPARROW-Engine and ONNX Runtime | Run the detector bundle on CPU or CUDA. Both upstream runtime repositories use MIT. [SPARROW-Engine](https://github.com/microsoft/SPARROW-Engine) · [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |

## Wildlife agent data and services

| Resource | Usage and attribution |
|---|---|
| iNaturalist API | The wildlife agent reads taxonomy, species profiles, record counts and monthly histograms at run time. Observation data belongs to its contributors under the license each one chose. Every answer lists the iNaturalist pages it used. [API documentation](https://api.inaturalist.org/v1/docs/) |
| GBIF API | The agent reads the GBIF backbone taxonomy and occurrence counts at run time. GBIF-mediated data is shared under CC0, CC BY or CC BY-NC by each publisher. [API documentation](https://techdocs.gbif.org/en/openapi/) · [Terms of use](https://www.gbif.org/terms) |
| Wikipedia | Species summaries reach the agent through iNaturalist taxon records and are attributed to Wikipedia in each answer. Text is available under CC BY-SA. |
| Claude Sonnet 4.5 (Anthropic, through Amazon Bedrock) | The default language model for the agent, reached with the course AWS account. The model and provider are configurable. [Wildlife agent guide](wildlife_agent.md) |

## Additional software

- Model training and transforms use [PyTorch](https://github.com/pytorch/pytorch) and [Torchvision](https://github.com/pytorch/vision).
- Image decoding and drawing use [Pillow](https://github.com/python-pillow/Pillow). Analysis and figures use [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), and [Matplotlib](https://matplotlib.org/).
- The web interface uses [Streamlit](https://streamlit.io/). The journal uses [SQLite](https://sqlite.org/).

For external code adapted in an individual submission, record the original source, applicable license, and changes at the point of use. Include any separate attribution or code-percentage disclosure required by the course.