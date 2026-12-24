"""CANVAS: Semantic Contrast Map (SCM) and Patch-Affinity Filtering (PAF).

Requires Python 3.10+ and PyTorch. Supply a frozen text encoder and projected visual features
from a dense CLIP method (MaskCLIP, SCLIP, ClearCLIP or NACLIP). Run the
encoders in evaluation mode, in float32, with the same image preprocessing
and checkpoint used for the baseline. For exact comparisons, reuse the same
normalized features. Small differences in upstream floating-point operations
can change the seed or move a patch across the PAF threshold.

Pass the filename stem from prompts/ to CANVAS.from_prompts. Each JSON file
stores an ordered lesion vocabulary and two reference groups. Only the
prompt sentences are encoded. Labels and concept names are metadata.

Example with a BiomedCLIP-style text encoder and one image::

    import torch
    from canvas import CANVAS, biomedclip_encoder

    model.eval()
    encode = biomedclip_encoder(model, tokenizer)
    canvas = CANVAS.from_prompts("BrainMRI", encode)  # once per dataset
    # Use projected features from your backbone, one image at a time.
    # dense_features excludes CLS and uses row-major spatial order.
    patches = torch.nn.functional.normalize(dense_features, dim=-1)  # [196, D]
    cls = torch.nn.functional.normalize(global_feature, dim=-1)     # [D]
    maps = canvas(patches, cls, grid=(14, 14))
    mask = canvas.segment(maps.refined, (image.height, image.width))
    scm_only = canvas.segment(maps.scm, (image.height, image.width))

Mask IDs follow the JSON lesion order starting at 0. Background is the
last ID, len(canvas.labels) - 1. No ground-truth class selection is used.
For optional SAM refinement on the three binary rare-cancer datasets, see
the example in sam_refinement.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

PROMPTS = Path(__file__).with_name("prompts")
ETA = {"radiology": 1.4, "non-radiology": 0.8}
EPS = 1e-8


class Maps(NamedTuple):
    """Class-first maps [C, grid_height, grid_width], excluding background."""

    scm: Tensor
    affinity: Tensor
    refined: Tensor


def biomedclip_encoder(model, tokenizer) -> Callable[[str], Tensor]:
    """Adapt a BiomedCLIP model with get_text_features to a single-string encoder."""
    device = next(model.parameters()).device

    def encode(text: str) -> Tensor:
        ids = tokenizer.encode(text, add_special_tokens=True)
        return model.get_text_features(torch.tensor([ids], device=device))[0]

    return encode


def semantic_contrast(patches: Tensor, prototypes: Tensor) -> Tensor:
    """SCM [N, C]. Normalize jointly over all patches and classes in one image."""
    similarity = patches @ prototypes.T
    contrast = similarity[:, :-1] - similarity[:, -1:]
    return (contrast - contrast.mean()) / (contrast.std() + EPS)


def _minmax(rows: Tensor) -> Tensor:
    lo = rows.min(dim=-1, keepdim=True).values
    hi = rows.max(dim=-1, keepdim=True).values
    return (rows - lo) / (hi - lo + EPS)


def patch_affinity(patches: Tensor, cls: Tensor, prompts: Tensor,
                   temperature: float = 0.8) -> Tensor:
    """CDAM affinity [N, N] between patch distributions over individual prompts.

    Keep the CLS token and full pairwise reduction order of the reference
    pass to avoid changing borderline PAF decisions through rounding.
    """
    tokens = torch.cat([cls[None], patches], dim=0)
    prob = torch.softmax(tokens @ prompts.T / temperature, dim=-1).T
    p, q = prob.unsqueeze(2), prob.unsqueeze(1)
    log_mid = torch.log((p + q) * 0.5 + EPS)
    js = 0.5 * (
        (p * (torch.log(p + EPS) - log_mid)).sum(0)
        + (q * (torch.log(q + EPS) - log_mid)).sum(0)
    )
    # Exclude the CLS column before normalizing each row over spatial patches.
    similarity = _minmax((1 - js)[:, 1:])
    affinity = _minmax(torch.softmax(similarity / temperature, dim=1))
    return affinity[1:]


def filter_patches(scm: Tensor, affinity: Tensor, tau: float = 0.6,
                   alpha: float = 0.5) -> tuple[Tensor, Tensor]:
    """PAF. Return refined scores and the seed affinity per class, both [N, C]."""
    seeds = scm.argmax(dim=0)
    selected = affinity[seeds].T
    refined = torch.where(selected < tau, scm * alpha, scm)
    return refined, selected


class CANVAS:
    """Reusable text embeddings and per-image inference for one vocabulary."""

    def __init__(self, labels: tuple[str, ...], prototypes: Tensor,
                 prompts: Tensor, eta: float):
        self.labels = labels
        self.prototypes = prototypes  # lesion centroids followed by the normal centroid
        self.prompts = prompts        # individual normal/abnormal vectors, interleaved
        self.eta = eta

    @classmethod
    @torch.inference_mode()
    def from_prompts(cls, dataset: str, encode: Callable[[str], Tensor],
                     directory: Path = PROMPTS) -> CANVAS:
        """Load a JSON file by stem. The encoder returns one projected vector [D].

        For each concept, keep all 50 entries in their original order, including
        repeated descriptions. Normalize each vector before averaging.
        """
        data = json.loads((Path(directory) / f"{dataset}.json").read_text(encoding="utf-8"))
        lesions = data["lesions"]
        labels = tuple(item["label"] for item in lesions) + ("background",)

        def embeddings(group: dict) -> Tensor:
            texts = group["prompts"]
            if len(texts) != 50:
                raise ValueError(f"Expected 50 prompts for {group['concept']}")
            vectors = []
            for text in texts:
                vector = encode(text)
                if vector.ndim != 1:
                    raise ValueError("encode(text) must return a vector of shape [D]")
                vectors.append(F.normalize(vector[None], dim=-1))
            return torch.cat(vectors)

        normal = embeddings(data["normal"])
        abnormal = embeddings(data["abnormal"])
        groups = [embeddings(item) for item in lesions] + [normal]
        prototypes = torch.cat([
            F.normalize(group.mean(0, keepdim=True), dim=-1) for group in groups
        ])
        prompts = torch.stack((normal, abnormal), dim=1).flatten(0, 1)
        return cls(labels, prototypes, prompts, ETA[data["domain"]])

    @torch.inference_mode()
    def __call__(self, patches: Tensor, cls: Tensor, grid: tuple[int, int] = (14, 14),
                 *, tau: float = 0.6, alpha: float = 0.5) -> Maps:
        """Run SCM and PAF on one image with unit-length inputs on the text device."""
        h, w = grid
        dim = self.prototypes.shape[1]
        if h * w < 2 or patches.shape != (h * w, dim) or cls.shape != (dim,):
            raise ValueError(f"Expected patches [{h*w}, {dim}] and cls [{dim}]")
        scm = semantic_contrast(patches, self.prototypes)
        pairwise = patch_affinity(patches, cls, self.prompts)
        refined, affinity = filter_patches(scm, pairwise, tau, alpha)

        def spatial(x: Tensor) -> Tensor:
            return x.T.reshape(-1, h, w)

        return Maps(spatial(scm), spatial(affinity), spatial(refined))

    @torch.inference_mode()
    def segment(self, scores: Tensor, size: tuple[int, int],
                *, eta: float | None = None) -> Tensor:
        """Upsample [C, h, w] on CPU before class competition at original (H, W).

        The default threshold is for BiomedCLIP. A tie with background goes
        to the foreground. Among tied lesions, the first label wins.
        """
        if scores.ndim != 3 or scores.shape[0] != len(self.labels) - 1:
            raise ValueError("Expected one score map per lesion class")
        full = F.interpolate(scores[None].cpu(), size=size, mode="bilinear",
                             align_corners=False)[0]
        best, winner = full.max(dim=0)
        threshold = self.eta if eta is None else eta
        return torch.where(best >= threshold, winner, len(self.labels) - 1)
