"""Unified pixel-exact ground-truth schema shared by R and Python KM generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator


class BBox(BaseModel):
    """Axis-aligned bounding box in image pixel coordinates (origin top-left)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @field_validator("x2")
    @classmethod
    def check_x_order(cls, v: float, info) -> float:
        x1 = info.data.get("x1")
        if x1 is not None and v < x1:
            raise ValueError(f"BBox x2 ({v}) < x1 ({x1})")
        return v

    @field_validator("y2")
    @classmethod
    def check_y_order(cls, v: float, info) -> float:
        y1 = info.data.get("y1")
        if y1 is not None and v < y1:
            raise ValueError(f"BBox y2 ({v}) < y1 ({y1})")
        return v

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class AxisTick(BaseModel):
    """Exact tick intersection with the axis spine plus its displayed label."""

    value: float
    label: str
    tick_px_x: float = Field(..., description="Exact x pixel where tick intersects axis spine")
    tick_px_y: float = Field(..., description="Exact y pixel where tick intersects axis spine")
    label_box: Optional[BBox] = Field(
        default=None, description="Bounding box of the printed tick text label"
    )


class CensoringPoint(BaseModel):
    """Single censoring mark in both data and image pixel coordinates."""

    time: float
    survival: float
    n_censor: int = 1
    px_x: float
    px_y: float


class ArmGroundTruth(BaseModel):
    """Complete data-space and pixel-space ground truth for one KM arm."""

    arm_id: int
    label: str
    color_rgb: tuple[int, int, int]
    linetype: str = "solid"
    linewidth_pt: float = 1.5
    censor_marker: Optional[str] = None
    legend_swatch_box: Optional[BBox] = None
    legend_text_box: Optional[BBox] = None
    n_init: int
    median_true: Optional[float] = None
    steps_data: list[tuple[float, float]] = Field(
        ..., description="Ordered (time, survival_or_cuminc) step coordinates in data units"
    )
    steps_px: list[tuple[float, float]] = Field(
        default_factory=list,
        description="Corresponding (px_x, px_y) vertices in image pixel coordinates",
    )
    censoring: list[CensoringPoint] = Field(default_factory=list)


class RiskTableRow(BaseModel):
    """One arm's row in the number-at-risk table."""

    arm_id: int
    label: str
    n_risk: list[int]
    aux_counts: Optional[list[int]] = Field(
        default=None,
        description="Optional parenthetical cumulative events or censoring counts",
    )
    cell_texts: list[str] = Field(default_factory=list)
    cell_boxes: list[Optional[BBox]] = Field(default_factory=list)
    label_box: Optional[BBox] = None


class RiskTableGroundTruth(BaseModel):
    """Structured risk table metadata and pixel boxes."""

    present: bool = False
    style: str = "none"  # none, absolute, nrisk_cumevents, nrisk_cumcensor, percentage
    timepoints: list[float] = Field(default_factory=list)
    rows: list[RiskTableRow] = Field(default_factory=list)
    table_box: Optional[BBox] = None


class LayoutBoxes(BaseModel):
    """Top-level structural bounding boxes for Stage 1 layout detection."""

    plot_panel: BBox
    x_axis_region: Optional[BBox] = None
    y_axis_region: Optional[BBox] = None
    legend_box: Optional[BBox] = None
    risk_table_box: Optional[BBox] = None
    inset_boxes: list[BBox] = Field(default_factory=list)


class DegradationParams(BaseModel):
    """Record of synthetic distortions applied synchronously to image and labels."""

    rotation_deg: float = 0.0
    dpi: float = 150.0
    jpeg_quality: Optional[int] = None
    pdf_roundtrip: bool = False
    grayscale: bool = False
    blur_sigma: float = 0.0
    noise_sigma: float = 0.0
    paper_tint: bool = False
    downscale_factor: float = 1.0


class SampleMetadata(BaseModel):
    """Unified metadata contract emitted by both R and Python generators."""

    schema_version: str = "1.0"
    sample_id: str
    engine: str  # r_ggsurvplot, r_ggplot2, r_base, py_sas, py_stata, py_prism, py_nejm, ...
    difficulty_tags: list[str] = Field(default_factory=list)
    image_file: str = "image.png"
    image_width: int
    image_height: int
    curve_type: Literal["survival", "cuminc"] = "survival"
    y_scale: Literal["proportion", "percent"] = "proportion"
    x_limits: tuple[float, float]
    y_limits: tuple[float, float]
    broken_y_axis: bool = False
    has_ci: bool = False
    ci_style: str = "none"
    has_median_lines: bool = False
    has_extrapolation: bool = False
    has_grid: bool = False
    censor_ticks_drawn: bool = True
    layout: LayoutBoxes
    x_ticks: list[AxisTick] = Field(default_factory=list)
    y_ticks: list[AxisTick] = Field(default_factory=list)
    arms: list[ArmGroundTruth] = Field(default_factory=list)
    risk_table: RiskTableGroundTruth = Field(default_factory=RiskTableGroundTruth)
    degradation: DegradationParams = Field(default_factory=DegradationParams)
    ipd_file: Optional[str] = "ipd.csv"
    arm_masks_file: Optional[str] = "masks/arm_masks.npz"
    censor_keypoints_file: Optional[str] = "masks/censor_keypoints.npz"
    nuisance_mask_file: Optional[str] = None


def save_sample_bundle(
    sample_dir: Path,
    meta: SampleMetadata,
    arm_masks: Optional[np.ndarray] = None,
    censor_keypoints: Optional[np.ndarray] = None,
    nuisance_mask: Optional[np.ndarray] = None,
    ipd_df: Optional[pd.DataFrame] = None,
) -> None:
    """Persist metadata, masks, keypoints, and true IPD into a unified sample folder."""
    sample_dir = Path(sample_dir)
    masks_dir = sample_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    if arm_masks is not None:
        np.savez_compressed(masks_dir / "arm_masks.npz", arm_masks=arm_masks.astype(np.uint8))
        meta.arm_masks_file = "masks/arm_masks.npz"

    if censor_keypoints is not None:
        # Shape (M, 3): [px_x, px_y, arm_id]
        np.savez_compressed(
            masks_dir / "censor_keypoints.npz",
            keypoints=censor_keypoints.astype(np.float32),
        )
        meta.censor_keypoints_file = "masks/censor_keypoints.npz"

    if nuisance_mask is not None:
        np.savez_compressed(
            masks_dir / "nuisance_mask.npz",
            nuisance_mask=nuisance_mask.astype(np.uint8),
        )
        meta.nuisance_mask_file = "masks/nuisance_mask.npz"

    if ipd_df is not None:
        ipd_df.to_csv(sample_dir / "ipd.csv", index=False)
        meta.ipd_file = "ipd.csv"

    (sample_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def load_sample_metadata(sample_dir: Path) -> SampleMetadata:
    """Load and validate a sample's meta.json."""
    meta_path = Path(sample_dir) / "meta.json"
    return SampleMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))


def validate_sample_bundle(sample_dir: Path) -> list[str]:
    """Check internal consistency of image, metadata, masks, and keypoints.

    Returns a list of error strings (empty list means completely valid).
    """
    errors: list[str] = []
    sample_dir = Path(sample_dir)
    try:
        meta = load_sample_metadata(sample_dir)
    except Exception as exc:  # noqa: BLE001
        return [f"meta.json failed validation: {exc}"]

    img_path = sample_dir / meta.image_file
    if not img_path.exists():
        errors.append(f"Missing image file: {img_path}")

    w, h = meta.image_width, meta.image_height
    panel = meta.layout.plot_panel
    if panel.x1 < -5 or panel.y1 < -5 or panel.x2 > w + 5 or panel.y2 > h + 5:
        errors.append(f"plot_panel {panel.as_list()} outside image bounds ({w}x{h})")

    if len(meta.x_ticks) < 2:
        errors.append(f"Expected >= 2 x_ticks, found {len(meta.x_ticks)}")
    if len(meta.y_ticks) < 2:
        errors.append(f"Expected >= 2 y_ticks, found {len(meta.y_ticks)}")
    if len(meta.arms) < 1:
        errors.append("No arms recorded in metadata")

    if meta.arm_masks_file:
        mask_path = sample_dir / meta.arm_masks_file
        if not mask_path.exists():
            errors.append(f"Missing arm_masks file: {mask_path}")
        else:
            arr = np.load(mask_path)["arm_masks"]
            if arr.shape != (len(meta.arms), h, w):
                errors.append(
                    f"arm_masks shape {arr.shape} != expected ({len(meta.arms)}, {h}, {w})"
                )
            for idx in range(len(meta.arms)):
                if int(arr[idx].sum()) == 0:
                    errors.append(f"Arm {idx} mask is completely empty")

    if meta.ipd_file:
        ipd_path = sample_dir / meta.ipd_file
        if not ipd_path.exists():
            errors.append(f"Missing IPD file: {ipd_path}")

    return errors
