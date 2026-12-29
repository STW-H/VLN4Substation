"""Local SAM 3.1 multiplex inference on an ordered RGB sequence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from PIL import Image

from substation_vln.common.config.loader import resolve_project_path


@dataclass(frozen=True)
class Detection:
    """A track ID is unique only inside one call to track()."""

    track_id: int
    score: float
    xyxy: tuple[int, int, int, int]  # half-open pixel bounds
    mask: np.ndarray


def decode_frame(output: dict, size: tuple[int, int], min_score: float) -> list[Detection]:
    """Convert native masks to original-resolution boxes, dropping empty tracks."""
    width, height = size
    ids = np.asarray(output["out_obj_ids"])
    scores = np.asarray(output["out_probs"])
    masks = np.asarray(output["out_binary_masks"], dtype=bool)
    if ids.ndim != 1 or scores.shape != ids.shape or masks.shape != (len(ids), height, width):
        raise ValueError("SAM 3.1 IDs, scores and masks must match the original frame")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("SAM 3.1 returned duplicate track IDs")
    result = []
    for track_id, score, mask in zip(ids, scores, masks):
        if not np.isfinite(score) or not min_score <= score <= 1 or not mask.any():
            continue
        # The predictor may remove overlapping pixels after computing its boxes.
        x = np.flatnonzero(mask.any(axis=0))
        y = np.flatnonzero(mask.any(axis=1))
        box = (int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1)
        result.append(Detection(int(track_id), float(score), box, mask))
    return result


class SAM31:
    """Load the local merged checkpoint once and start fresh tracks for each clip."""

    def __init__(self, config: dict):
        source = resolve_project_path(config["source_dir"]).resolve()
        checkpoint = resolve_project_path(config["checkpoint"])
        self.min_score = float(config["min_score"])
        if not 0 <= self.min_score <= 1:
            raise ValueError("sam31.min_score must be between 0 and 1")
        for path in (source / "sam3/model_builder.py", checkpoint):
            if not path.is_file():
                raise FileNotFoundError(path)

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("SAM 3.1 requires a CUDA GPU")
        # Resolve the pinned source checkout without adding a permanent PYTHONPATH.
        sys.path.insert(0, str(source))
        try:
            from sam3 import model_builder
        finally:
            sys.path.pop(0)
        if Path(model_builder.__file__).resolve() != source / "sam3/model_builder.py":
            raise RuntimeError(f"Unexpected SAM 3 source: {model_builder.__file__}")
        predictor = model_builder.build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint), use_fa3=False, use_rope_real=False,
            async_loading_frames=False,
        )
        # The upstream wrapper enters autocast at construction. Limit it to track().
        predictor.bf16_context.__exit__(None, None, None)
        predictor.model.tracker.bf16_context.__exit__(None, None, None)
        self.model = predictor.model

    def track(self, images: Sequence[Image.Image], prompt: str) -> list[list[Detection]]:
        """Track a text concept across one short sequence, including single images."""
        import torch

        if not images or not prompt.strip():
            raise ValueError("Provide at least one frame and a non-empty text prompt")
        size = images[0].size
        if any(image.size != size for image in images):
            raise ValueError("All frames in a clip must have the same dimensions")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # Use model.init_state directly. The upstream session wrapper passes an
            # offload_state_to_cpu argument that multiplex.init_state does not accept.
            state = self.model.init_state(resource_path=list(images))
            _, first = self.model.add_prompt(
                state, frame_idx=0, text_str=prompt.strip(), output_prob_thresh=self.min_score
            )
            if len(images) == 1:
                return [decode_frame(first, size, self.min_score)]
            frames = {}
            for index, output in self.model.propagate_in_video(
                state, start_frame_idx=0, output_prob_thresh=self.min_score
            ):
                frames[index] = decode_frame(output, size, self.min_score)
            if set(frames) != set(range(len(images))):
                raise RuntimeError("Incomplete SAM 3.1 video output")
            return [frames[i] for i in range(len(images))]
