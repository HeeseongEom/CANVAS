# CANVAS: Contrast against normality with visual affinity for zero-shot medical lesion segmentation

Dong Un Kang, Heeseong Eum, Kyu Sung Choi, Se Young Chun

This repository contains the [CANVAS implementation](canvas.py), [text prompts for 11 datasets](prompts/), and [optional SAM refinement](sam_refinement.py) for three rare-cancer datasets.

## Abstract

Subtle lesions can be difficult to distinguish from surrounding tissue using absolute image–text similarity. CANVAS compares each image patch with descriptions of both lesions and normal tissue. The **Semantic Contrast Map (SCM)** measures the difference in similarity and normalizes it across the image. **Patch-Affinity Filtering (PAF)** then suppresses responses from patches that are semantically inconsistent with the highest-scoring patch for each lesion class. Across eight datasets spanning six imaging modalities, CANVAS improved training-free segmentation baselines by an average of 7.2 mIoU points. On three rare-cancer datasets, combining CANVAS with SAM approached the performance of fully supervised nnU-Net without target-domain training.

## Usage

Use Python 3.10+ and PyTorch. CANVAS operates on projected features from a frozen vision–language model. Bring your own encoder, tokenizer and dense feature extractor. We evaluated MaskCLIP, SCLIP, ClearCLIP and NACLIP with BiomedCLIP.

### CANVAS

The example uses STS. To switch datasets, pass the corresponding [JSON filename](prompts/) without its extension. Each file contains 50 descriptions per lesion class and 50 each for normal and abnormal tissue.

```python
import torch.nn.functional as F
from canvas import CANVAS, biomedclip_encoder

# Initialize once per dataset with your BiomedCLIP model and tokenizer.
model.eval()
encode = biomedclip_encoder(model, tokenizer)
canvas = CANVAS.from_prompts("STS", encode)

# For one image, supply FP32 features in the same space and on the same device
# as the text encoder. Dense patches are in row-major order, excluding CLS.
patches = F.normalize(dense_features, dim=-1)  # [196, D]
cls = F.normalize(global_feature, dim=-1)      # [D] from the standard vision pass
maps = canvas(patches, cls, grid=(14, 14))
labels = canvas.segment(maps.refined, (image.height, image.width))
```

Here `image` is the original PIL image. Use `maps.scm` for SCM alone and `maps.affinity` to inspect the seed affinities. With a different text interface, supply an `encode(text)` function returning one projected vector of shape `[D]`.

Label IDs follow `canvas.labels` in JSON order, with background last. The BiomedCLIP defaults are η = 1.4 for radiology and 0.8 for non-radiology, τ = 0.6 and α = 0.5 for PAF.

### Optional SAM refinement

For STS, Adrenal-ACC and Wilms, install [Segment Anything](https://github.com/facebookresearch/segment-anything) and download the [SAM ViT-H checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth).

```bash
python -m pip install numpy opencv-python torchvision git+https://github.com/facebookresearch/segment-anything.git
```

```python
import numpy as np
from sam_refinement import load_sam, refine_with_sam

predictor = load_sam("sam_vit_h_4b8939.pth", device="cuda")
rgb = np.asarray(image.convert("RGB"))
refined = refine_with_sam(predictor, rgb, labels)
lesion_mask = refined == 0  # lesion ID 0, background ID 1
```

The largest predicted component supplies one box. Tied components share that box. Empty predictions remain background. After SAM, we retain the largest components up to the number of input contours, keeping area ties. We use no ground-truth prompts or SAM quality cutoff.

## Acknowledgments

We thank the authors of [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), [BiomedCoOp](https://github.com/HealthX-Lab/BiomedCoOp), [CDAM](https://github.com/janeyeon/CDAM-CLIP), [MedCLIP-SAMv2](https://github.com/HealthX-Lab/MedCLIP-SAMv2) and [Segment Anything](https://github.com/facebookresearch/segment-anything), as well as the developers of MaskCLIP, SCLIP, ClearCLIP and NACLIP, for their contributions.
