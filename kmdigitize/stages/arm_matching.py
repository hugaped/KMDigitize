"""Multi-cue Arm <-> Legend <-> Floating Label <-> Risk-Table matching helpers."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Literal, Optional, Sequence

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from kmdigitize.ml.decoding.step_decoder import eval_step_curve_y_at_x
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, y_scale_divisor
from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, ParsedRiskTable
from kmdigitize.reconstruction.guyot import _prepare_curve
from kmdigitize.reconstruction.stats import _km_eval_at
from kmdigitize.schema import BBox
from kmdigitize.stages.state import (
    ArmMatchInfo,
    ExtractedArm,
    _sample_dominant_color,
    extract_n_from_label,
)


# Reject statistical callouts, axis captions, and standalone time-unit headers while
# permitting clinical arm regimens that include treatment durations (e.g. 'Chemo (6 months)', M7 fix).
_NON_ARM_FLOATING_RE = re.compile(
    r"(\bhr\b|hazard\s+ratio|log[\s-]?rank|\bp\s*[=<>≤≥]|95%\s*ci|\bci\b\s*[,:=]|"
    r"\bmedian\b|follow[\s-]?up|"
    r"^\s*(?:time\s*(?:\([^)]*\))?|(?:time\s+(?:in|to|from|since)\b.*)|"
    r"(?:months?|years?|days?|weeks?)(?:\s+(?:from|since|after)\b.*)?)\s*$|"
    r"no\.?\s*at\s*risk|number\s+at\s+risk|overall\s+survival|progression[\s-]?free|"
    r"event[\s-]?free|cumulative\s+incidence|probability|proportion|percent|\bcensor(?:ed|ing)?\b)",
    re.IGNORECASE,
)


def _match_traced_arms_to_floating_labels(
    arms: list[ExtractedArm],
    image: Image.Image,
    panel: BBox,
    ocr: OfflineOCR,
    legend_box: Optional[BBox] = None,
    inset_boxes: Sequence[BBox] = (),
    risk_table: Optional[ParsedRiskTable] = None,
) -> None:
    """Match swatch-free floating direct curve labels (e.g. NEJM/NICE CheckMate-816, AZD1222) to generic arms.

    Groups vertically stacked multi-line text blocks inside the plot panel and right margin, filters
    numeric/statistical callouts and boxed legends, deduplicates repeated in-panel vs right-margin
    label pairs, and assigns each generic arm to its spatially closest label block via Hungarian matching.
    """
    generic_idx = [i for i, a in enumerate(arms) if re.fullmatch(r"Arm \d+", a.label or "") and len(a.steps_px) >= 2]
    if not generic_idx:
        return

    srch = BBox(
        x1=float(max(0.0, panel.x1 + 0.08 * panel.width)),
        y1=float(max(0.0, panel.y1 - 8.0)),
        x2=float(min(float(image.width), panel.x2 + 0.36 * panel.width)),
        y2=float(min(float(image.height), panel.y2)),
    )
    if srch.width < 30.0 or srch.height < 30.0:
        return

    raw_toks = ocr.read_crop(image, srch)
    if not raw_toks:
        return

    # 1. Keep only alphabetic arm-like text tokens outside a detected legend_box
    #    (Stage 1 frequently tags floating direct arm labels as `inset_clutter`, so filter stat callouts by text,
    #    while excluding compact boxed legends where text position does NOT correspond to individual curve heights!)
    cand_toks: list[OCRToken] = []
    for t in raw_toks:
        txt = (t.text or "").strip()
        if sum(ch.isalpha() for ch in txt) < 3:
            continue
        if _NON_ARM_FLOATING_RE.search(txt):
            continue
        if legend_box is not None and (
            legend_box.x1 - 4.0 <= t.cx <= legend_box.x2 + 4.0
            and legend_box.y1 - 4.0 <= t.cy <= legend_box.y2 + 4.0
        ):
            continue
        cand_toks.append(t)

    if not cand_toks:
        return

    # 2. Group vertically stacked multi-line label fragments into cohesive text blocks
    #    (never merge a new line into a block that ALREADY matches a risk-table row label!)
    rt_real_labels = (
        [rl for rl in risk_table.row_labels if rl and not re.fullmatch(r"Arm \d+", rl.strip())]
        if (risk_table is not None and risk_table.row_labels)
        else []
    )
    cand_toks.sort(key=lambda t: (t.cy, t.cx))
    med_h = float(np.median([max(6.0, t.box.height) for t in cand_toks]))
    blocks: list[dict[str, object]] = []
    for t in cand_toks:
        placed = False
        for blk in blocks:
            bx1, by1, bx2, by2 = float(blk["x1"]), float(blk["y1"]), float(blk["x2"]), float(blk["y2"])
            bcx = 0.5 * (bx1 + bx2)
            bw = max(1.0, bx2 - bx1)
            h_ov = min(t.box.x2, bx2) - max(t.box.x1, bx1)
            aligned_x = (h_ov > 0.0) or (abs(t.cx - bcx) <= 0.45 * max(bw, t.box.width) + 28.0)
            v_gap = t.box.y1 - by2
            same_line = abs(t.cy - 0.5 * (by1 + by2)) <= 0.65 * med_h and abs(t.box.x1 - bx2) <= 2.2 * med_h
            if (aligned_x and -0.4 * med_h <= v_gap <= max(14.0, 1.25 * med_h)) or same_line:
                toks_list = blk["tokens"]
                assert isinstance(toks_list, list)
                if rt_real_labels and not same_line:
                    cur_txt = " ".join(tk.text.strip() for tk in toks_list).strip()
                    cur_best = max(_text_similarity(cur_txt, rl) for rl in rt_real_labels)
                    merged_best = max(_text_similarity(f"{cur_txt} {t.text.strip()}", rl) for rl in rt_real_labels)
                    # Do not glue a separate adjacent arm label onto an already-complete arm label!
                    if cur_best >= 0.80 and merged_best <= cur_best + 0.02:
                        continue
                toks_list.append(t)
                blk["x1"] = min(bx1, t.box.x1)
                blk["y1"] = min(by1, t.box.y1)
                blk["x2"] = max(bx2, t.box.x2)
                blk["y2"] = max(by2, t.box.y2)
                placed = True
                break
        if not placed:
            blocks.append(
                {
                    "tokens": [t],
                    "x1": float(t.box.x1),
                    "y1": float(t.box.y1),
                    "x2": float(t.box.x2),
                    "y2": float(t.box.y2),
                }
            )

    parsed_blocks: list[tuple[str, float, float]] = []
    for blk in blocks:
        toks_list = blk["tokens"]
        assert isinstance(toks_list, list)
        toks_list.sort(key=lambda tk: (round(tk.cy / max(med_h * 0.7, 1.0)), tk.cx))
        full_txt = " ".join(tk.text.strip() for tk in toks_list).strip()
        if sum(ch.isalpha() for ch in full_txt) < 3 or _NON_ARM_FLOATING_RE.search(full_txt):
            continue
        cx = 0.5 * (float(blk["x1"]) + float(blk["x2"]))
        cy = 0.5 * (float(blk["y1"]) + float(blk["y2"]))
        parsed_blocks.append((full_txt, cx, cy))

    if not parsed_blocks:
        return

    # 3. Deduplicate repeated near-identical labels (e.g. in-panel & right-margin copies on CheckMate-816)
    #    Use strict SequenceMatcher ratio (NOT substring bonus!) so 'Chemotherapy' never merges into 'Nivolumab + chemotherapy'!
    def _clean_norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

    groups: list[list[tuple[str, float, float]]] = []
    for pb in parsed_blocks:
        merged = False
        c_pb = _clean_norm(pb[0])
        for grp in groups:
            if SequenceMatcher(None, c_pb, _clean_norm(grp[0][0])).ratio() >= 0.85:
                grp.append(pb)
                merged = True
                break
        if not merged:
            groups.append([pb])

    # When a risk table has real non-generic arm names, prefer floating label groups matching those row labels
    if rt_real_labels:
        rt_matched_groups = [
            grp for grp in groups if max(_text_similarity(grp[0][0], rl) for rl in rt_real_labels) >= 0.45
        ]
        if len(rt_matched_groups) >= len(generic_idx):
            groups = rt_matched_groups

    if not groups:
        return

    # 4. Score vertical/endpoint distance from each label group to each generic arm trajectory
    n_g = len(generic_idx)
    n_l = len(groups)
    dist_mat = np.full((n_g, n_l), 1e6, dtype=np.float64)

    for gi, arm_i in enumerate(generic_idx):
        steps = arms[arm_i].steps_px
        xs = [p[0] for p in steps]
        min_x, max_x = min(xs), max(xs)
        end_y = steps[-1][1]
        for lj, grp in enumerate(groups):
            best_d = 1e6
            for _txt, bx, by in grp:
                if bx > max_x + 15.0:
                    d = abs(by - end_y) + 0.12 * (bx - max_x)
                else:
                    qx = float(np.clip(bx, min_x, max_x))
                    y_at = eval_step_curve_y_at_x(steps, qx)
                    d = abs(by - float(y_at)) if y_at is not None else 1e6
                if d < best_d:
                    best_d = d
            dist_mat[gi, lj] = best_d

    r_ind, c_ind = linear_sum_assignment(dist_mat)
    max_dist = max(95.0, 0.30 * panel.height)
    min_margin = max(12.0, 0.04 * panel.height)
    # Global assignment gap: cost increase if we forbid the chosen pair (captures mutual exclusivity across arms!)
    opt_total = float(sum(dist_mat[r, c] for r, c in zip(r_ind.tolist(), c_ind.tolist())))

    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        d_best = float(dist_mat[ri, ci])
        alts = [float(dist_mat[ri, k]) for k in range(n_l) if k != ci]
        local_margin = (min(alts) - d_best) if alts else 999.0
        # Compute swap/alternative global margin by forbidding (ri, ci)
        global_margin = local_margin
        if n_g >= 2 and n_l >= 2:
            alt_mat = dist_mat.copy()
            alt_mat[ri, ci] = 1e6
            ar, ac = linear_sum_assignment(alt_mat)
            alt_total = float(sum(alt_mat[r, c] for r, c in zip(ar.tolist(), ac.tolist())))
            if alt_total < 5e5:
                global_margin = max(local_margin, alt_total - opt_total)
        if d_best <= max_dist and (global_margin >= min_margin or n_g == 1):
            arm_obj = arms[generic_idx[ri]]
            chosen_lbl = groups[ci][0][0]
            arm_obj.label = chosen_lbl
            if arm_obj.n_init_hint is None:
                arm_obj.n_init_hint = extract_n_from_label(chosen_lbl)


def _rgb_to_lab(rgb: tuple[int, int, int] | np.ndarray) -> np.ndarray:
    """Convert an sRGB 0..255 triple to perceptual CIE Lab (D65) for robust curve/swatch/RT color matching."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    x = (0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]) / 0.95047
    y = (0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]) / 1.00000
    z = (0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f = np.where(np.array([x, y, z]) > eps, np.cbrt(np.maximum(np.array([x, y, z]), 0.0)), (kap * np.array([x, y, z]) + 16.0) / 116.0)
    return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])], dtype=np.float64)


def _delta_e_lab(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    """Perceptual CIE76 Lab color distance between two RGB triples."""
    return float(np.linalg.norm(_rgb_to_lab(rgb1) - _rgb_to_lab(rgb2)))


def _sample_risk_table_row_colors(
    image: Image.Image,
    rt_box: BBox,
    parsed_rt: ParsedRiskTable,
    panel_left_x: float,
) -> Optional[list[Optional[tuple[int, int, int]]]]:
    """Sample dominant ink RGB color for each risk-table row (handles R survminer colored labels/dashes/digits).

    Returns None on standard all-black monochrome risk tables so color cues are ONLY activated when
    rows are genuinely color-encoded (>=1 chromatic row and meaningful pairwise color spread).
    """
    if not parsed_rt.row_ys or len(parsed_rt.row_ys) != len(parsed_rt.n_risk_matrix) or len(parsed_rt.row_ys) < 2:
        return None
    w, h = image.size
    ys = parsed_rt.row_ys
    steps = [abs(b - a) for a, b in zip(ys, ys[1:]) if abs(b - a) > 4.0]
    hh = max(7, min(18, int(round(0.38 * float(np.median(steps)))))) if steps else 11
    arr_full = np.asarray(image.convert("RGB"), dtype=np.float32)

    lx1 = max(0, int(np.floor(rt_box.x1)))
    lx2 = min(w, int(np.ceil(max(panel_left_x + 4.0, rt_box.x1 + 24.0))))
    rx2 = min(w, int(np.ceil(rt_box.x2)))

    row_cols: list[Optional[tuple[int, int, int]]] = []
    any_chromatic = False

    for ry in ys:
        y1 = max(0, int(round(ry)) - hh)
        y2 = min(h, int(round(ry)) + hh + 1)
        if y2 - y1 < 4 or rx2 - lx1 < 12:
            row_cols.append(None)
            continue
        strip_full = arr_full[y1:y2, lx1:rx2]
        bg = np.median(strip_full.reshape(-1, 3), axis=0)

        def _extract_chromatic_or_ink(patch: np.ndarray, min_chroma_px: int) -> tuple[Optional[tuple[int, int, int]], bool]:
            if patch.size == 0:
                return None, False
            flat = patch.reshape(-1, 3)
            dist = np.linalg.norm(flat - bg[None, :], axis=1)
            ink_px = flat[dist > 35.0]
            if len(ink_px) < 4:
                return None, False
            sat = np.max(ink_px, axis=1) - np.min(ink_px, axis=1)
            chroma_px = ink_px[sat >= 35.0]
            if len(chroma_px) >= min_chroma_px:
                top_n = max(min_chroma_px, len(chroma_px) // 2)
                top_idx = np.argsort(-sat[sat >= 35.0])[:top_n]
                med = np.median(chroma_px[top_idx], axis=0)
                return (int(round(med[0])), int(round(med[1])), int(round(med[2]))), True
            # Achromatic ink (e.g. black row alongside red/green rows in Circulation/survminer!)
            dark_n = max(4, len(ink_px) // 2)
            dark_idx = np.argsort(-dist[dist > 35.0])[:dark_n]
            med = np.median(ink_px[dark_idx], axis=0)
            return (int(round(med[0])), int(round(med[1])), int(round(med[2]))), False

        # 1. Prefer left label / colored-dash swatch region; fall back to full numeric row (e.g. colored digits)
        left_patch = arr_full[y1:y2, lx1:lx2] if lx2 > lx1 + 4 else np.empty((0, 0, 3), dtype=np.float32)
        col_l, is_ch_l = _extract_chromatic_or_ink(left_patch, min_chroma_px=6)
        if is_ch_l and col_l is not None:
            row_cols.append(col_l)
            any_chromatic = True
            continue
        col_f, is_ch_f = _extract_chromatic_or_ink(strip_full, min_chroma_px=15)
        if is_ch_f and col_f is not None:
            row_cols.append(col_f)
            any_chromatic = True
            continue
        row_cols.append(col_l if col_l is not None else col_f)

    if not any_chromatic:
        return None
    valid_cols = [c for c in row_cols if c is not None]
    if len(valid_cols) < 2:
        return None
    # Verify rows actually differ in color (not a uniformly tinted table with all identical blue text!)
    max_pair_de = max(
        _delta_e_lab(valid_cols[a], valid_cols[b])
        for a in range(len(valid_cols))
        for b in range(a + 1, len(valid_cols))
    )
    if max_pair_de < 18.0:
        return None
    return row_cols


def _line_style_from_1d_ink(ink_1d: np.ndarray) -> Optional[tuple[float, float]]:
    """Compute ``(duty_cycle, transitions_per_100px)`` from a 1D boolean ink strip along a stroke."""
    n = int(len(ink_1d))
    if n < 10:
        return None
    arr = np.asarray(ink_1d, dtype=bool)
    duty = float(np.mean(arr))
    # Count ink <-> background transitions (0 for solid lines; high for dashed/dotted lines)
    n_trans = int(np.sum(arr[1:] != arr[:-1]))
    trans_per_100 = 100.0 * float(n_trans) / float(max(1, n - 1))
    return duty, trans_per_100


def _extract_swatch_line_style(image: Image.Image, sb: BBox) -> Optional[tuple[float, float]]:
    """Estimate monochrome line-style ``(duty_cycle, transitions_per_100px)`` from a legend swatch box."""
    w_img, h_img = image.size
    sx1 = max(0, int(np.floor(sb.x1)))
    sy1 = max(0, int(np.floor(sb.y1)))
    sx2 = min(w_img, max(sx1 + 2, int(np.ceil(sb.x2))))
    sy2 = min(h_img, max(sy1 + 2, int(np.ceil(sb.y2))))
    if (sx2 - sx1) < 10 or (sy2 - sy1) < 2:
        return None
    crop = np.asarray(image.crop((sx1, sy1, sx2, sy2)).convert("RGB"), dtype=np.float32)
    # Estimate local paper background from border rows/brightest quartile so solid swatches spanning full box work cleanly
    flat = crop.reshape(-1, 3)
    lum = 0.299 * flat[:, 0] + 0.587 * flat[:, 1] + 0.114 * flat[:, 2]
    top_q = flat[lum >= np.percentile(lum, 75)]
    bg = np.median(top_q, axis=0) if len(top_q) >= 4 else np.array([255.0, 255.0, 255.0], dtype=np.float32)
    dist = np.linalg.norm(crop - bg[None, None, :], axis=2)
    ink = dist > 42.0
    if not np.any(ink):
        return None
    # Select the stroke's vertical band (rows around peak horizontal ink support)
    row_cnt = ink.sum(axis=1)
    y_best = int(np.argmax(row_cnt))
    y_lo = max(0, y_best - 1)
    y_hi = min(ink.shape[0], y_best + 2)
    ink_1d = ink[y_lo:y_hi, :].any(axis=0)
    # Trim empty left/right box margins so swatch padding doesn't bias solid-line duty cycle below 1.0!
    on_idx = np.where(ink_1d)[0]
    if len(on_idx) < 4:
        return None
    x_a, x_b = int(on_idx[0]), int(on_idx[-1])
    if (x_b - x_a + 1) < 10:
        return None
    return _line_style_from_1d_ink(ink_1d[x_a : x_b + 1])


def _extract_arm_line_style(
    image: Image.Image,
    steps_px: Sequence[tuple[float, float]],
) -> Optional[tuple[float, float]]:
    """Estimate monochrome line-style ``(duty_cycle, transitions_per_100px)`` along horizontal arm plateaus."""
    if len(steps_px) < 2:
        return None
    arr_rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h_img, w_img = arr_rgb.shape[:2]
    # Global paper background estimate from brightest pixels
    sample = arr_rgb[:: max(1, h_img // 64), :: max(1, w_img // 64)].reshape(-1, 3)
    lum_s = 0.299 * sample[:, 0] + 0.587 * sample[:, 1] + 0.114 * sample[:, 2]
    bg = np.median(sample[lum_s >= np.percentile(lum_s, 75)], axis=0)

    total_len = 0.0
    w_duty = 0.0
    w_trans = 0.0
    for k in range(len(steps_px) - 1):
        x0, y0 = float(steps_px[k][0]), float(steps_px[k][1])
        x1, _y1 = float(steps_px[k + 1][0]), float(steps_px[k + 1][1])
        # Horizontal segment of right-continuous step curve sits at height y0 across [x0, x1]
        ix0 = max(0, int(round(x0)) + 2)
        ix1 = min(w_img - 1, int(round(x1)) - 2)
        if ix1 - ix0 < 12:
            continue
        iy = int(np.clip(round(y0), 0, h_img - 1))
        y_lo = max(0, iy - 2)
        y_hi = min(h_img, iy + 3)
        strip = arr_rgb[y_lo:y_hi, ix0 : ix1 + 1]
        ink_1d = (np.linalg.norm(strip - bg[None, None, :], axis=2) > 42.0).any(axis=0)
        desc = _line_style_from_1d_ink(ink_1d)
        if desc is not None:
            seg_len = float(ix1 - ix0 + 1)
            w_duty += desc[0] * seg_len
            w_trans += desc[1] * seg_len
            total_len += seg_len
    if total_len < 16.0:
        return None
    return w_duty / total_len, w_trans / total_len


def _line_style_distance(s1: tuple[float, float], s2: tuple[float, float]) -> float:
    """Distance between two ``(duty_cycle, transitions_per_100px)`` monochrome line-style descriptors."""
    return 2.0 * abs(float(s1[0]) - float(s2[0])) + 0.06 * abs(float(s1[1]) - float(s2[1]))


def _match_traced_arms_to_legend(
    arms: list[ExtractedArm],
    image: Image.Image,
    swatches: list[BBox],
    legend_tokens: list[OCRToken],
    max_color_dist: float = 80.0,
    min_color_margin: float = 18.0,
    ocr: Optional[OfflineOCR] = None,
    legend_box: Optional[BBox] = None,
) -> None:
    """Attach legend labels, (n=...) hints, and swatch boxes to Pass-1 traced arms by stroke colour.

    Supports both vertical multi-row legends AND horizontal single-line legends (e.g., JACC / R survminer
    top/bottom strips where DBNet merges '— Arm A — Arm B' into one token) by cropping each individual
    swatch's right-hand label slot with batched cell OCR.
    """
    if not arms or not swatches:
        return
    sw_labels = _extract_legend_labels_for_swatches(swatches, legend_tokens)

    # Detect horizontal/multi-column legends (any 2 swatches sharing a row) OR missing/merged legend tokens
    has_horiz_pair = False
    for i in range(len(swatches)):
        cy_i = 0.5 * (swatches[i].y1 + swatches[i].y2)
        for j in range(i + 1, len(swatches)):
            cy_j = 0.5 * (swatches[j].y1 + swatches[j].y2)
            tol_h = max(14.0, 1.2 * max(swatches[i].height, swatches[j].height))
            if abs(cy_i - cy_j) <= tol_h:
                has_horiz_pair = True
                break
        if has_horiz_pair:
            break

    has_generic_or_merged = (
        not legend_tokens
        or any(re.fullmatch(r"Arm \d+", lbl) for lbl in sw_labels)
        or (len(swatches) >= 2 and len(legend_tokens) == 1)
    )
    if ocr is not None and (has_horiz_pair or has_generic_or_merged) and hasattr(ocr, "read_cells_batch"):
        slot_boxes: list[BBox] = []
        slot_indices: list[int] = []
        w_img, h_img = float(image.width), float(image.height)
        for i, sb in enumerate(swatches):
            scy = 0.5 * (sb.y1 + sb.y2)
            tol_y = max(14.0, 1.2 * sb.height)
            next_right_x = min(
                [
                    other.x1 - 3.0
                    for j, other in enumerate(swatches)
                    if j != i and abs(0.5 * (other.y1 + other.y2) - scy) <= tol_y and other.x1 > sb.x2
                ],
                default=(
                    float(legend_box.x2 + 4.0)
                    if (legend_box is not None and legend_box.x2 > sb.x2 + 8.0)
                    else min(w_img, sb.x2 + max(180.0, 0.22 * w_img))
                ),
            )
            sx1 = min(w_img - 4.0, sb.x2 + 2.0)
            sx2 = min(w_img, next_right_x)
            half_h = max(14.0, 0.75 * sb.height)
            sy1 = max(0.0, (legend_box.y1 - 2.0) if (legend_box is not None and not has_horiz_pair is False and legend_box.height <= 90.0) else (scy - half_h))
            sy2 = min(h_img, (legend_box.y2 + 2.0) if (legend_box is not None and not has_horiz_pair is False and legend_box.height <= 90.0) else (scy + half_h))
            if sx2 - sx1 >= 10.0 and sy2 - sy1 >= 8.0:
                slot_boxes.append(BBox(x1=sx1, y1=sy1, x2=sx2, y2=sy2))
                slot_indices.append(i)
        if slot_boxes:
            try:
                slot_res = ocr.read_cells_batch(image, slot_boxes)  # type: ignore[attr-defined]
                import unicodedata

                for idx_s, (stxt, sconf) in zip(slot_indices, slot_res):
                    norm_s = unicodedata.normalize("NFKC", (stxt or "").strip())
                    clean_stxt = re.sub(r"^[\s—–\-•·+|:]+", "", norm_s)
                    clean_stxt = re.sub(r"[\s|:]+$", "", clean_stxt).strip()
                    if clean_stxt and sconf >= 0.25:
                        sw_labels[idx_s] = clean_stxt
            except Exception:
                pass

    sw_colors: list[tuple[int, int, int]] = []
    for sb in swatches:
        sx1, sy1 = max(0, int(np.floor(sb.x1))), max(0, int(np.floor(sb.y1)))
        sx2 = min(image.width, max(sx1 + 2, int(np.ceil(sb.x2))))
        sy2 = min(image.height, max(sy1 + 2, int(np.ceil(sb.y2))))
        sw_arr = np.asarray(image.crop((sx1, sy1, sx2, sy2)).convert("RGB"), dtype=np.uint8)
        sw_colors.append(_sample_dominant_color(sw_arr))

    n_a, n_s = len(arms), len(swatches)
    dist = np.zeros((n_a, n_s), dtype=np.float64)
    for i, arm in enumerate(arms):
        for j, sc in enumerate(sw_colors):
            dist[i, j] = _delta_e_lab(arm.color_rgb, sc)

    # Perceptual Lab distance thresholds (~28 Lab ≈ 75 RGB; margin ~8 Lab ≈ 18 RGB)
    max_lab_dist = 36.0 if max_color_dist >= 75.0 else float(max_color_dist * 0.45)
    min_lab_margin = 7.0 if min_color_margin >= 15.0 else float(min_color_margin * 0.4)
    r_ind, c_ind = linear_sum_assignment(dist)
    matched_arms: set[int] = set()
    matched_swatches: set[int] = set()
    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        d_best = float(dist[ri, ci])
        alts = [float(dist[ri, k]) for k in range(n_s) if k != ci]
        margin = (min(alts) - d_best) if alts else 999.0
        if d_best <= max_lab_dist and (margin >= min_lab_margin or (n_a == 1 and n_s == 1)):
            lbl = sw_labels[ci]
            if lbl and not re.fullmatch(r"Arm \d+", lbl):
                arms[ri].label = lbl
                arms[ri].n_init_hint = extract_n_from_label(lbl)
            arms[ri].swatch_box = swatches[ci]
            matched_arms.add(ri)
            matched_swatches.add(ci)

    # M7 fix: Monochrome line-style (solid vs dashed/dotted duty-cycle & transition-rate) matching
    # for color-indistinguishable unmatched arms & swatches (e.g. B&W osteoporosis/vintage figures).
    unmatched_a = [i for i in range(n_a) if i not in matched_arms]
    unmatched_s = [j for j in range(n_s) if j not in matched_swatches]
    if len(unmatched_a) >= 2 and len(unmatched_s) >= 2:
        max_sw_de = max(
            (_delta_e_lab(sw_colors[unmatched_s[p]], sw_colors[unmatched_s[q]])
             for p in range(len(unmatched_s)) for q in range(p + 1, len(unmatched_s))),
            default=0.0,
        )
        max_arm_de = max(
            (_delta_e_lab(arms[unmatched_a[p]].color_rgb, arms[unmatched_a[q]].color_rgb)
             for p in range(len(unmatched_a)) for q in range(p + 1, len(unmatched_a))),
            default=0.0,
        )
        if max_sw_de < 14.0 or max_arm_de < 14.0:
            arm_styles = [_extract_arm_line_style(image, arms[i].steps_px) for i in unmatched_a]
            sw_styles = [_extract_swatch_line_style(image, swatches[j]) for j in unmatched_s]
            if all(s is not None for s in arm_styles) and all(s is not None for s in sw_styles):
                s_dist = np.zeros((len(unmatched_a), len(unmatched_s)), dtype=np.float64)
                for ii, a_st in enumerate(arm_styles):
                    for jj, sw_st in enumerate(sw_styles):
                        s_dist[ii, jj] = _line_style_distance(a_st, sw_st)  # type: ignore[arg-type]
                sr_ind, sc_ind = linear_sum_assignment(s_dist)
                opt_sum = float(sum(s_dist[r, c] for r, c in zip(sr_ind.tolist(), sc_ind.tolist())))
                for r_loc, c_loc in zip(sr_ind.tolist(), sc_ind.tolist()):
                    d_best = float(s_dist[r_loc, c_loc])
                    alts = [float(s_dist[r_loc, k]) for k in range(len(unmatched_s)) if k != c_loc]
                    loc_margin = (min(alts) - d_best) if alts else 999.0
                    # Global swap margin catches 2-arm solid-vs-dashed separation even when one arm is slightly noisy
                    alt_mat = s_dist.copy()
                    alt_mat[r_loc, c_loc] = 1e6
                    ar2, ac2 = linear_sum_assignment(alt_mat)
                    alt_sum = float(sum(alt_mat[r, c] for r, c in zip(ar2.tolist(), ac2.tolist())))
                    eff_margin = max(loc_margin, (alt_sum - opt_sum) if alt_sum < 5e5 else loc_margin)
                    if d_best <= 0.50 and eff_margin >= 0.22:
                        ri = unmatched_a[r_loc]
                        ci = unmatched_s[c_loc]
                        lbl = sw_labels[ci]
                        if lbl and not re.fullmatch(r"Arm \d+", lbl):
                            arms[ri].label = lbl
                            arms[ri].n_init_hint = extract_n_from_label(lbl)
                        arms[ri].swatch_box = swatches[ci]


def _extract_legend_labels_for_swatches(
    swatches: list[BBox],
    legend_tokens: list[OCRToken],
) -> list[str]:
    """Pair each legend swatch box with the OCR label text immediately to its right on the same line."""
    if not swatches:
        return []
    if not legend_tokens:
        return [f"Arm {i + 1}" for i in range(len(swatches))]

    labels: list[str] = []
    for i, sb in enumerate(swatches):
        scy = 0.5 * (sb.y1 + sb.y2)
        tol_y = max(12.0, 1.1 * sb.height)
        # Collect tokens to the right of swatch center on the same horizontal row, stopping before any next swatch to the right
        next_right_x = min(
            [other.x1 for j, other in enumerate(swatches) if j != i and abs(0.5 * (other.y1 + other.y2) - scy) <= tol_y and other.x1 > sb.x2],
            default=float("inf"),
        )
        row_toks = [
            t for t in legend_tokens
            if abs(t.cy - scy) <= tol_y and t.cx > sb.x1 and t.cx < next_right_x
        ]
        row_toks.sort(key=lambda t: t.cx)
        txt = " ".join(t.text.strip() for t in row_toks).strip()
        labels.append(txt or f"Arm {i + 1}")
    return labels


def _normalize_label_for_similarity(s: str) -> str:
    """Normalize an arm/row label while preserving clinical inequality & +/- biomarker polarity (M7 fix).

    Prevents biomarker strata such as 'Cemiplimab, PD-L1 ≥1%' vs 'Cemiplimab, PD-L1 <1%' or
    'HER2+' vs 'HER2-' from collapsing to identical strings!
    """
    txt = (s or "").lower()
    txt = txt.replace("≥", " gte ").replace(">=", " gte ")
    txt = txt.replace("≤", " lte ").replace("<=", " lte ")
    txt = txt.replace(">", " gt ").replace("<", " lt ")
    # Convert trailing biomarker polarity signs attached to tokens ('her2+', 'pd-l1-') without touching 'A + B'
    txt = re.sub(r"(?<=[a-z0-9])\+(?=$|[\s,;)])", " pos ", txt)
    txt = re.sub(r"(?<=[a-z0-9])-(?=$|[\s,;)])", " neg ", txt)
    return re.sub(r"[^a-z0-9]+", " ", txt).strip()


def _text_similarity(a: str, b: str) -> float:
    """Normalized fuzzy similarity between an arm legend label and a risk-table row label."""
    ca = _normalize_label_for_similarity(a)
    cb = _normalize_label_for_similarity(b)
    if not ca or not cb:
        return 0.0
    # Ignore generic placeholder labels ("Arm 1", "Arm 2")
    if re.fullmatch(r"arm \d+", ca) or re.fullmatch(r"arm \d+", cb):
        return 0.0
    seq_sim = SequenceMatcher(None, ca, cb).ratio()
    toks_a = set(ca.split())
    toks_b = set(cb.split())
    jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
    # Only grant substring bonus when strings have comparable lengths (prevents 'Chemotherapy' scoring 0.85 vs 'Nivolumab + chemotherapy'!)
    len_ratio = min(len(ca), len(cb)) / max(1, max(len(ca), len(cb)))
    substr_bonus = 0.85 if ((ca in cb or cb in ca) and min(len(ca), len(cb)) >= 3 and len_ratio >= 0.65) else 0.0
    base_sim = max(seq_sim, jaccard, substr_bonus)

    # Penalize direct polarity contradictions (e.g. 'PD-L1 ≥1%' vs 'PD-L1 <1%', 'HER2+' vs 'HER2-')
    hi_toks = {"gt", "gte"}
    lo_toks = {"lt", "lte"}
    opp_ineq = (bool(toks_a & hi_toks) and bool(toks_b & lo_toks) and not (toks_a & lo_toks) and not (toks_b & hi_toks)) or (
        bool(toks_a & lo_toks) and bool(toks_b & hi_toks) and not (toks_a & hi_toks) and not (toks_b & lo_toks)
    )
    opp_pol = ("pos" in toks_a and "neg" in toks_b and "neg" not in toks_a and "pos" not in toks_b) or (
        "neg" in toks_a and "pos" in toks_b and "pos" not in toks_a and "neg" not in toks_b
    )
    if opp_ineq or opp_pol:
        return base_sim * 0.55
    return base_sim


def _survival_vs_risk_consistency(
    arm: ExtractedArm,
    risk_times: list[float],
    risk_counts: list[Optional[int]],
    curve_type: Literal["survival", "cuminc"],
    y_scale: Literal["proportion", "percent"],
    start_time: float = 0.0,
    study_retention_at_t: Optional[dict[float, float]] = None,
) -> float:
    """Score consistency in [0, 1] between a curve's S(t) trajectory and a risk-table row's n_risk(t)/n_0.

    Under non-negative censoring, n_risk(t) / n_0 <= S(t) (up to small discretization noise).
    When ``study_retention_at_t`` (estimated shared administrative retention 1 - C(t) across arms)
    is provided, compares ``n_risk(t)/n_0`` against ``S(t) * retention(t)`` so higher-survival arms
    naturally align with higher risk-fraction rows rather than lower-survival curves!
    """
    valid = [(float(rt), int(nr)) for rt, nr in zip(risk_times, risk_counts) if nr is not None]
    if len(valid) < 2 or valid[0][1] <= 0 or len(arm.times) < 2:
        return 0.5
    t_norm, s_norm = _prepare_curve(arm.times, arm.values, curve_type=curve_type, y_scale=y_scale, start_time=start_time)
    t0_ref, n0_int = valid[0]
    n0 = float(n0_int)
    s0_ref = max(_km_eval_at(t_norm, s_norm, t0_ref), 0.05)
    violations: list[float] = []
    gaps: list[float] = []
    for rt, nr in valid[1:]:
        r_frac = float(nr) / n0
        s_at = _km_eval_at(t_norm, s_norm, rt)
        cond_s = min(1.0, s_at / s0_ref)
        # Positive violation when risk fraction exceeds conditional survival S(t)/S(t0)
        violations.append(max(0.0, r_frac - cond_s - 0.015))
        ret = study_retention_at_t.get(rt, 1.0) if study_retention_at_t is not None else 1.0
        expected_r = cond_s * ret
        gaps.append(abs(expected_r - r_frac))
    mean_viol = float(np.mean(violations))
    mean_gap = float(np.mean(gaps))
    # Heavy penalty for physical violations + preference for shared-censoring alignment
    return float(np.clip(np.exp(-12.0 * mean_viol) * np.exp(-3.0 * mean_gap), 0.0, 1.0))


def match_arms_to_risk_table(
    arms: list[ExtractedArm],
    risk_table: Optional[ParsedRiskTable],
    curve_type: Literal["survival", "cuminc"] = "survival",
    y_scale: Literal["proportion", "percent"] = "proportion",
    start_time: float = 0.0,
    manual_mapping: Optional[dict[int, Optional[int]]] = None,
) -> list[ArmMatchInfo]:
    """Match extracted curve arms 1-to-1 with parsed risk-table rows using text + statistical consistency.

    Always produces a best-guess pairing so downstream reconstruction can proceed, while flagging
    ``needs_review=True`` whenever text cues are absent/weak and risk-drop consistency cannot
    cleanly distinguish two arms.
    """
    if not arms:
        return []

    if risk_table is None or not risk_table.n_risk_matrix:
        return [
            ArmMatchInfo(
                arm_id=a.arm_id,
                arm_label=a.label,
                risk_row_idx=None,
                risk_row_label=None,
                match_confidence=1.0,
                match_reason="no_risk_table",
                needs_review=False,
            )
            for a in arms
        ]

    n_arms = len(arms)
    n_rows = len(risk_table.n_risk_matrix)

    if manual_mapping is not None:
        out: list[ArmMatchInfo] = []
        for a in arms:
            r_i = manual_mapping.get(a.arm_id)
            if r_i is not None and 0 <= r_i < n_rows:
                rlbl = risk_table.row_labels[r_i]
                out.append(
                    ArmMatchInfo(
                        arm_id=a.arm_id,
                        arm_label=a.label if not re.fullmatch(r"Arm \d+", a.label) else rlbl,
                        risk_row_idx=r_i,
                        risk_row_label=rlbl,
                        match_confidence=1.0,
                        match_reason="user_override",
                        needs_review=False,
                    )
                )
            else:
                out.append(
                    ArmMatchInfo(
                        arm_id=a.arm_id,
                        arm_label=a.label,
                        risk_row_idx=None,
                        risk_row_label=None,
                        match_confidence=1.0,
                        match_reason="user_unmatched",
                        needs_review=False,
                    )
                )
        return out

    # Estimate study-wide administrative retention 1 - C(t) = mean(r_frac(t)) / mean(S(t)) across arms
    study_ret: Optional[dict[float, float]] = None
    if n_arms >= 2 and n_rows >= 2 and risk_table.timepoints:
        prep_curves = [
            _prepare_curve(a.times, a.values, curve_type=curve_type, y_scale=y_scale, start_time=start_time)
            for a in arms
            if len(a.times) >= 2
        ]
        if prep_curves:
            ret_map: dict[float, float] = {}
            for col_j, rt in enumerate(risk_table.timepoints):
                r_fracs = []
                for row in risk_table.n_risk_matrix:
                    if row and row[0] is not None and row[0] > 0 and col_j < len(row) and row[col_j] is not None:
                        r_fracs.append(float(row[col_j]) / float(row[0]))
                s_vals = [_km_eval_at(tn, sn, float(rt)) for tn, sn in prep_curves]
                if r_fracs and s_vals and float(np.mean(s_vals)) > 0.05:
                    ret_map[float(rt)] = float(np.clip(float(np.mean(r_fracs)) / float(np.mean(s_vals)), 0.05, 1.0))
            if ret_map:
                study_ret = ret_map

    text_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    stat_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    color_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    color_de_mat = np.full((n_arms, n_rows), 999.0, dtype=np.float64)
    n_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    rt_cols = risk_table.row_colors_rgb if (risk_table.row_colors_rgb and len(risk_table.row_colors_rgb) == n_rows) else None
    has_color_cue = False
    if rt_cols is not None and sum(c is not None for c in rt_cols) >= 2:
        # Also verify extracted arms themselves have distinct colors (skip monochrome curve plots)
        arm_cols = [a.color_rgb for a in arms]
        arm_spread = max(
            (_delta_e_lab(arm_cols[p], arm_cols[q]) for p in range(n_arms) for q in range(p + 1, n_arms)),
            default=0.0,
        )
        if arm_spread >= 16.0:
            has_color_cue = True

    # M7 fix: activate n_init_hint <-> risk-table N0 cue when legend supplied (n=...) hints and rows have distinct N0
    rt_n0s: list[Optional[int]] = [
        (int(row[0]) if (row and row[0] is not None and int(row[0]) > 0) else None)
        for row in risk_table.n_risk_matrix
    ]
    valid_rt_n0s = [v for v in rt_n0s if v is not None]
    has_n_cue = (
        any(a.n_init_hint is not None and a.n_init_hint >= 2 for a in arms)
        and len(valid_rt_n0s) >= 2
        and (max(valid_rt_n0s) - min(valid_rt_n0s)) >= max(2, int(round(0.02 * max(valid_rt_n0s))))
    )

    for i, arm in enumerate(arms):
        for j in range(n_rows):
            text_mat[i, j] = _text_similarity(arm.label, risk_table.row_labels[j])
            stat_mat[i, j] = _survival_vs_risk_consistency(
                arm,
                risk_table.timepoints,
                risk_table.n_risk_matrix[j],
                curve_type,
                y_scale,
                start_time=start_time,
                study_retention_at_t=study_ret,
            )
            if has_color_cue and rt_cols is not None and rt_cols[j] is not None:
                de = _delta_e_lab(arm.color_rgb, rt_cols[j])  # type: ignore[arg-type]
                color_de_mat[i, j] = de
                color_mat[i, j] = float(np.exp(-de / 28.0))
            if has_n_cue and arm.n_init_hint is not None and rt_n0s[j] is not None:
                rel_diff = abs(float(arm.n_init_hint) - float(rt_n0s[j])) / max(0.05 * float(rt_n0s[j]), 2.0)
                n_mat[i, j] = float(np.exp(-rel_diff))

    # Combined score: strong weight on text + perceptual CIE Lab RT-row color + legend N0 hint + drop consistency
    if has_color_cue:
        has_strong_text = float(np.max(text_mat)) >= 0.55
        if has_strong_text:
            base_mat = 0.45 * text_mat + 0.40 * color_mat + 0.15 * stat_mat
        else:
            base_mat = 0.70 * color_mat + 0.30 * stat_mat
    else:
        base_mat = 0.65 * text_mat + 0.35 * stat_mat
    score_mat = (0.80 * base_mat + 0.20 * n_mat) if has_n_cue else base_mat
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    assigned = {int(r): int(c) for r, c in zip(row_ind.tolist(), col_ind.tolist())}

    results: list[ArmMatchInfo] = []
    for i, arm in enumerate(arms):
        j = assigned.get(i)
        if j is None:
            results.append(
                ArmMatchInfo(
                    arm_id=arm.arm_id,
                    arm_label=arm.label,
                    risk_row_idx=None,
                    risk_row_label=None,
                    match_confidence=0.0,
                    match_reason="more_arms_than_risk_rows",
                    needs_review=True,
                )
            )
            continue

        t_sim = float(text_mat[i, j])
        s_sim = float(stat_mat[i, j])
        c_sim = float(color_mat[i, j])
        c_de = float(color_de_mat[i, j])
        # Margins against second-best alternative row for this arm
        alt_scores = [float(score_mat[i, k]) for k in range(n_rows) if k != j]
        margin = float(score_mat[i, j] - max(alt_scores)) if alt_scores else 1.0
        alt_ts = [float(text_mat[i, k]) for k in range(n_rows) if k != j]
        t_margin = float(t_sim - max(alt_ts)) if alt_ts else 1.0
        alt_des = [float(color_de_mat[i, k]) for k in range(n_rows) if k != j]
        de_margin = (min(alt_des) - c_de) if alt_des else 999.0

        # Check unique exact/near-exact N0 match from legend '(n=...)' hint (M7)
        n_exact_unique = False
        if has_n_cue and arm.n_init_hint is not None and rt_n0s[j] is not None:
            err_best = abs(int(arm.n_init_hint) - int(rt_n0s[j]))
            tol_best = max(1, int(round(0.01 * int(rt_n0s[j]))))
            alt_n_errs = [
                abs(int(arm.n_init_hint) - int(rt_n0s[k]))
                for k in range(n_rows)
                if k != j and rt_n0s[k] is not None
            ]
            min_alt_n_err = min(alt_n_errs) if alt_n_errs else 999999
            n_exact_unique = bool(
                err_best <= tol_best and min_alt_n_err >= max(3, int(round(0.05 * int(rt_n0s[j])))) and s_sim >= 0.50
            )

        if t_sim >= 0.65:
            # C3/M7 runner-up margin test: prevent near-tied labels ('Dose 10mg' vs 'Dose 20mg') from auto-accepting!
            clear_t_margin = (t_margin >= 0.08) or (n_rows == 1) or (t_sim >= 0.98 and t_margin > 0.0)
            if clear_t_margin:
                conf = float(np.clip(0.75 + 0.25 * t_sim, 0.0, 1.0))
                reason = f"text_match ({t_sim:.2f}, margin={t_margin:.2f})"
                review = False
            elif n_exact_unique:
                conf = float(np.clip(0.80 + 0.15 * t_sim, 0.0, 0.96))
                reason = f"text_and_n_init_match ({t_sim:.2f}, N={arm.n_init_hint})"
                review = False
            else:
                conf = float(np.clip(0.55 + 0.20 * t_sim, 0.0, 0.78))
                reason = f"ambiguous_text_match ({t_sim:.2f}, margin={t_margin:.2f})"
                review = True
        elif has_color_cue and c_de <= 26.0 and de_margin >= 8.0:
            conf = float(np.clip(0.72 + 0.25 * c_sim, 0.0, 0.97))
            reason = f"color_match (dE={c_de:.1f}, margin={de_margin:.1f})"
            review = False
        elif n_exact_unique:
            conf = 0.88
            reason = f"n_init_match (N={arm.n_init_hint})"
            review = False
        elif n_arms == 1 and n_rows == 1:
            conf = 0.95
            reason = "single_arm"
            review = False
        elif margin >= 0.15 and s_sim >= 0.55:
            conf = float(np.clip(0.60 + 0.35 * margin, 0.0, 0.92))
            reason = f"risk_drop_consistency (margin={margin:.2f})"
            review = margin < 0.22
        else:
            conf = float(np.clip(0.35 + 0.40 * score_mat[i, j], 0.10, 0.65))
            reason = f"low_confidence_best_guess (text={t_sim:.2f}, stat={s_sim:.2f}, margin={margin:.2f})"
            review = True

        rlbl = risk_table.row_labels[j]
        display_lbl = rlbl if (re.fullmatch(r"Arm \d+", arm.label) and not re.fullmatch(r"Arm \d+", rlbl)) else arm.label
        results.append(
            ArmMatchInfo(
                arm_id=arm.arm_id,
                arm_label=display_lbl,
                risk_row_idx=j,
                risk_row_label=rlbl,
                match_confidence=conf,
                match_reason=reason,
                needs_review=review,
            )
        )
    return results

