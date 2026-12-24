"""Optional CANVAS + SAM refinement for STS, Adrenal-ACC and Wilms.

Requires NumPy, OpenCV, PyTorch, Meta's segment_anything package and the
original SAM ViT-H checkpoint (sam_vit_h_4b8939.pth). Use an RGB uint8
image at its original size, not the normalized input to the vision encoder.

Example following the single-image example in canvas.py, with a binary dataset::

    import numpy as np
    from sam_refinement import load_sam, refine_with_sam

    predictor = load_sam("sam_vit_h_4b8939.pth", device="cuda")  # reuse across images
    rgb = np.asarray(image.convert("RGB"))
    labels = canvas.segment(maps.refined, rgb.shape[:2])  # radiology eta = 1.4
    refined = refine_with_sam(predictor, rgb, labels)
    lesion = refined == 0

Both input and output use CANVAS class IDs: lesion 0, background 1.
For the original multi-method evaluation, stack the binary label maps for
the same image along axis 0. The reference batch contained the baseline
and CANVAS maps for MaskCLIP, SCLIP, ClearCLIP and NACLIP. Sorting unique
boxes and batching them together reproduces the decoder's execution order.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from segment_anything import SamPredictor


def load_sam(checkpoint: str | Path, device: str = "cuda") -> SamPredictor:
    """Load frozen ViT-H once. The paper used FP32 with TF32 disabled."""
    from segment_anything import SamPredictor, sam_model_registry

    model = sam_model_registry["vit_h"](checkpoint=str(checkpoint))
    model.requires_grad_(False)
    return SamPredictor(model.to(device=device, dtype=torch.float32).eval())


def _largest(mask: np.ndarray, count: int) -> np.ndarray:
    """Keep the top connected components by area, including ties at the cutoff."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n == 1 or count < 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    cutoff = np.sort(areas)[-min(count, len(areas))]
    keep = np.r_[False, areas >= cutoff]
    return keep[labels]


def _box_prompt(foreground: np.ndarray) -> tuple[tuple[int, ...] | None, int]:
    """One joint XYXY box and the number of external contours it encloses."""
    largest = _largest(foreground, 1)
    contours, _ = cv2.findContours(
        largest.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, 0
    height, width = foreground.shape
    x, y, w, h = cv2.boundingRect(np.concatenate(contours))
    # Match the reference convention, including its right/bottom edge clipping.
    box = (x, y, min(x + w, width - 1), min(y + h, height - 1))
    return box, len(contours)


@torch.inference_mode()
def refine_with_sam(predictor: SamPredictor, image: np.ndarray,
                    labels: torch.Tensor) -> torch.Tensor:
    """Refine [H, W] or [methods, H, W] label IDs, returning CPU int64 IDs.

    Each map gets one box or stays all background. SAM returns one binary
    mask per box. Its quality score is unused. No ground truth is required.
    The predictor caches the image embedding and must not be shared across
    concurrent calls on different images.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB image")
    if labels.ndim not in (2, 3) or tuple(labels.shape[-2:]) != image.shape[:2]:
        raise ValueError("Expected labels at the original image resolution")
    masks = labels.detach().cpu()
    if masks.dtype == torch.bool or not ((masks == 0) | (masks == 1)).all():
        raise ValueError("Pass binary CANVAS class IDs (0 lesion, 1 background)")
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)

    prompts = [_box_prompt(mask) for mask in (masks == 0).numpy()]
    boxes = sorted({box for box, _ in prompts if box is not None})
    result = torch.ones(masks.shape, dtype=torch.long)
    if boxes:
        predictor.set_image(np.ascontiguousarray(image))
        decoded = {}
        for start in range(0, len(boxes), 8):
            batch = boxes[start:start + 8]
            xyxy = torch.tensor(batch, dtype=torch.float32, device=predictor.device)
            transformed = predictor.transform.apply_boxes_torch(xyxy, image.shape[:2])
            predictions, _, _ = predictor.predict_torch(
                point_coords=None, point_labels=None, boxes=transformed,
                multimask_output=False,
            )
            decoded.update(zip(batch, predictions[:, 0].cpu().numpy()))

        for i, (box, count) in enumerate(prompts):
            if box is not None:
                result[i][torch.from_numpy(_largest(decoded[box], count))] = 0
    return result[0] if labels.ndim == 2 else result
