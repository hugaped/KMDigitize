"""Structured risk-table matrix parser supporting standard, parenthetical, interleaved-event, comma-thousands, redacted, and SAS tables."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from kmdigitize.schema import BBox


_CELL_RE = re.compile(r"^\s*([\d,]+)(?:\s*\(\s*([\d,]+)\s*\))?\s*$")
_PARENS_ONLY_RE = re.compile(r"^\s*\(\s*([\d,]+)\s*\)\s*$")
_DECIMAL_RE = re.compile(r"^\s*\d+\.\d+\s*%?\s*$")
_REDACTED_RE = re.compile(r"^\s*(?:<|<=|≤)\s*(\d+)\s*$")


@dataclass
class OCRToken:
    """Single text token produced by an offline OCR backend."""

    text: str
    box: BBox
    confidence: float = 1.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.box.x1 + self.box.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.box.y1 + self.box.y2)


@dataclass
class ParsedRiskTable:
    """Parsed risk-table matrix with per-cell confidence warnings for UI review."""

    timepoints: list[float]
    row_labels: list[str]
    n_risk_matrix: list[list[Optional[int]]]
    aux_matrix: Optional[list[list[Optional[int]]]] = None
    aux_kind: Optional[Literal["cumevents", "cumcensor"]] = None
    interval_events_matrix: Optional[list[list[Optional[int]]]] = None
    warnings: list[str] = field(default_factory=list)


def parse_risk_cell(text: str) -> tuple[Optional[int], Optional[int]]:
    """Parse '17,662', '120 (14)', or '84' -> (n_risk, optional_aux_count)."""
    cleaned = text.strip().replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    m = _CELL_RE.match(cleaned)
    if not m:
        return None, None
    n_risk = int(m.group(1).replace(",", ""))
    aux = int(m.group(2).replace(",", "")) if m.group(2) else None
    return n_risk, aux


def parse_interleaved_event(text: str) -> Optional[int]:
    """Parse standalone parenthetical interval event count like '(4)' or '(12)'."""
    cleaned = text.strip().replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    m = _PARENS_ONLY_RE.match(cleaned)
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def parse_risk_table_tokens(
    tokens: list[OCRToken],
    tick_x_positions: list[float],
    tick_values: list[float],
    panel_left_x: float,
    row_merge_tol_px: Optional[float] = None,
) -> ParsedRiskTable:
    """Group OCR tokens inside the risk-table box into (arms x timepoints) rows and verify monotonicity.

    Handles:
    - Standard integer cells & comma-separated thousands ('17,662')
    - Inline parenthetical counts ('120 (14)') AND OCR-split adjacent tokens ('120' + '(14)')
    - Interleaved parenthetical interval events between x-ticks ('441  (4)  422  (5)  411', NEJM/Lancet/Stata)
    - Privacy-redacted small cells ('<10', '≤5', JAMA) flagged as None with warning
    - Non-risk decimal percentage rows ('27.3  51.8  57.8') rejected with warning
    - Wrapped multi-line left-margin arm labels merged with their nearest numeric row
    - Stacked 'No. of Events' / 'Number Censored' sub-tables cleanly stopped before merging as fake arms
    """
    warnings: list[str] = []
    if not tokens or not tick_x_positions:
        return ParsedRiskTable(timepoints=list(tick_values), row_labels=[], n_risk_matrix=[], warnings=["Empty risk table"])

    # Scale row merge tolerance dynamically by median OCR box height when not explicitly provided
    if row_merge_tol_px is None:
        heights = [max(1.0, t.box.height) for t in tokens if t.box.height > 0.5]
        med_h = float(np.median(heights)) if heights else 14.0
        eff_tol = max(6.0, 0.65 * med_h)
    else:
        eff_tol = float(row_merge_tol_px)

    # Sort all tokens top-to-bottom and cluster into horizontal rows FIRST (so stacked section headers stay intact)
    sorted_tokens = sorted(tokens, key=lambda t: t.cy)
    row_clusters: list[list[OCRToken]] = []
    for tok in sorted_tokens:
        if not row_clusters or abs(tok.cy - float(np.mean([x.cy for x in row_clusters[-1]]))) > eff_tol:
            row_clusters.append([tok])
        else:
            row_clusters[-1].append(tok)

    risk_header_re = re.compile(
        r"(no\.?\s*at\s*risk|numbers?\s+at\s+risk|patients?\s+at\s+risk|subjects?\s+at\s+risk|"
        r"no\.?\s*of\s*patients?\b|\bat\s+risk\b)",
        re.IGNORECASE,
    )
    stop_section_re = re.compile(
        r"(no\.?\s*of\s*(events?|censored)|numbers?\s+of\s*(events?|censored)|cumulative\s+(events?|censored|incidence))",
        re.IGNORECASE,
    )
    aux_censor_re = re.compile(
        r"\b(cens(?:ored|oring|\.)?|lost\s+to\s+follow|withdr(?:awn|awal))\b",
        re.IGNORECASE,
    )
    aux_event_re = re.compile(
        r"\b(events?|deaths?|fail(?:ures?)?|prog(?:ress(?:ion|ed))?|relaps(?:e|es)|inciden(?:ce|t))\b",
        re.IGNORECASE,
    )
    header_texts: list[str] = []

    # Ensure ticks are sorted left-to-right
    order_t = np.argsort(np.asarray(tick_x_positions, dtype=np.float64))
    tick_xs = np.asarray(tick_x_positions, dtype=np.float64)[order_t]
    tick_vals_sorted = [float(tick_values[i]) for i in order_t]
    col_spacing = float(np.median(np.diff(tick_xs))) if len(tick_xs) >= 2 else 80.0
    max_col_dist = col_spacing * 0.45

    row_labels: list[str] = []
    row_ys: list[float] = []
    last_label_y: Optional[float] = None
    n_risk_matrix: list[list[Optional[int]]] = []
    aux_matrix: list[list[Optional[int]]] = []
    iv_matrix: list[list[Optional[int]]] = []
    any_aux = False
    any_iv = False
    pending_label_parts: list[tuple[float, str]] = []  # Wrapped label line preceding a numeric row

    for cluster in row_clusters:
        cluster.sort(key=lambda t: t.cx)
        row_text = " ".join(t.text.strip() for t in cluster)
        row_cy = float(np.mean([t.cy for t in cluster]))

        # Stop cleanly if a stacked "No. of Events" / "Cumulative Events" sub-table starts after risk rows
        if stop_section_re.search(row_text) and not risk_header_re.search(row_text):
            if n_risk_matrix:
                warnings.append(f"Stopped before stacked sub-table header ('{row_text}')")
                break
            continue

        # Drop standard "Number at risk" header row (only if it has no numeric cells)
        in_table_tokens = [t for t in cluster if t.cx >= panel_left_x - col_spacing * 0.35]
        n_int_cells = sum(1 for t in in_table_tokens if parse_risk_cell(t.text)[0] is not None)
        if risk_header_re.search(row_text) and n_int_cells == 0:
            header_texts.append(row_text)
            continue

        # Reject non-risk decimal rows (e.g., landmark survival/incidence % tables like '27.3  51.8  57.8')
        n_decimal = sum(1 for t in in_table_tokens if _DECIMAL_RE.match(t.text.strip()))
        if n_decimal >= 2 and n_decimal >= n_int_cells:
            warnings.append("Skipped non-risk decimal row (likely landmark percentage table)")
            continue

        label_parts: list[str] = []
        row_nr: list[Optional[int]] = [None] * len(tick_xs)
        row_aux: list[Optional[int]] = [None] * len(tick_xs)
        row_iv: list[Optional[int]] = [None] * max(0, len(tick_xs) - 1)
        redacted_notes: list[tuple[int, str]] = []
        near_tick_parens: list[tuple[float, int]] = []

        for tok in cluster:
            # 1. Standalone parenthetical count: interleaved between ticks OR OCR-split next to a tick cell
            iv_val = parse_interleaved_event(tok.text)
            if iv_val is not None and tok.cx >= panel_left_x - col_spacing * 0.35:
                placed_iv = False
                if len(tick_xs) >= 2 and tok.cx >= tick_xs[0]:
                    for j in range(len(tick_xs) - 1):
                        dx = tick_xs[j + 1] - tick_xs[j]
                        if dx > 1e-6 and (tick_xs[j] + 0.22 * dx) <= tok.cx <= (tick_xs[j + 1] - 0.22 * dx):
                            row_iv[j] = iv_val
                            any_iv = True
                            placed_iv = True
                            break
                if not placed_iv:
                    near_tick_parens.append((tok.cx, iv_val))
                continue

            # 2. Privacy-redacted small cells (e.g., '<10', '≤5') aligned to a tick column
            if _REDACTED_RE.match(tok.text.strip()) and tok.cx >= panel_left_x - col_spacing * 0.35:
                col_i = int(np.argmin(np.abs(tick_xs - tok.cx)))
                if abs(tick_xs[col_i] - tok.cx) <= max_col_dist:
                    redacted_notes.append((col_i, tok.text.strip()))
                    continue

            # 3. Standard integer or inline parenthetical cell
            nr, aux = parse_risk_cell(tok.text)
            if nr is not None and tok.cx >= panel_left_x - col_spacing * 0.35:
                col_i = int(np.argmin(np.abs(tick_xs - tok.cx)))
                if abs(tick_xs[col_i] - tok.cx) <= max_col_dist:
                    row_nr[col_i] = nr
                    if aux is not None:
                        row_aux[col_i] = aux
                        any_aux = True
                    continue

            # 4. Otherwise treat as part of the arm label on the left
            if tok.cx < tick_xs[0] - col_spacing * 0.15:
                if not risk_header_re.search(tok.text):
                    label_parts.append(tok.text.strip())

        # Attach any OCR-split near-tick parenthetical tokens '(14)' to their nearest tick column's row_aux
        for px_c, aux_v in near_tick_parens:
            col_i = int(np.argmin(np.abs(tick_xs - px_c)))
            if abs(tick_xs[col_i] - px_c) <= max_col_dist and row_aux[col_i] is None:
                row_aux[col_i] = aux_v
                any_aux = True

        # Handle label-only rows (wrapped multi-line arm labels): chain arbitrary continuation lines below
        # the current arm row via `last_label_y`, or buffer preceding lines in `pending_label_parts`!
        if all(v is None for v in row_nr):
            if label_parts:
                frag = " ".join(label_parts).strip()
                if last_label_y is not None and (row_cy - last_label_y) <= 2.5 * eff_tol:
                    # Continuation line directly beneath previous arm label (supports 3-8+ wrapped lines!)
                    if row_labels[-1].startswith("Arm "):
                        row_labels[-1] = frag
                    else:
                        row_labels[-1] = f"{row_labels[-1]} {frag}".strip()
                    last_label_y = row_cy
                else:
                    pending_label_parts.append((row_cy, frag))
            continue

        # Prepend any pending wrapped label line directly above this numeric row
        prefix_frags = [frag for py, frag in pending_label_parts if (row_cy - py) <= 2.6 * eff_tol]
        pending_label_parts.clear()
        full_label = " ".join(prefix_frags + label_parts).strip()
        lbl = full_label or f"Arm {len(row_labels) + 1}"

        row_labels.append(lbl)
        row_ys.append(row_cy)
        last_label_y = row_cy
        n_risk_matrix.append(row_nr)
        aux_matrix.append(row_aux)
        iv_matrix.append(row_iv)

        for col_i, raw_red in redacted_notes:
            warnings.append(
                f"Row '{lbl}' col {col_i} (t={tick_vals_sorted[col_i]:g}): privacy-redacted cell '{raw_red}' — review manually"
            )

        # Monotonicity check: n.risk must be non-increasing over time!
        prev_val: Optional[int] = None
        for c_i, val in enumerate(row_nr):
            if val is not None:
                if prev_val is not None and val > prev_val:
                    warnings.append(
                        f"Row '{lbl}' col {c_i} (t={tick_vals_sorted[c_i]:g}): n.risk increased ({prev_val} -> {val}) — check OCR"
                    )
                prev_val = val

    if not n_risk_matrix and not warnings:
        warnings.append("No numeric risk-table rows detected")

    detected_aux_kind: Optional[Literal["cumevents", "cumcensor"]] = None
    if any_aux:
        header_blob = " ".join(header_texts)
        has_cens_hdr = bool(aux_censor_re.search(header_blob))
        has_ev_hdr = bool(aux_event_re.search(header_blob))
        if has_cens_hdr and not has_ev_hdr:
            detected_aux_kind = "cumcensor"
        elif has_ev_hdr and not has_cens_hdr:
            detected_aux_kind = "cumevents"
        else:
            warnings.append(
                "Detected parenthetical numbers in risk table with unspecified header (events vs censored) — "
                "ignored in IPD reconstruction until clarified in Risk Table & Mode."
            )

    return ParsedRiskTable(
        timepoints=tick_vals_sorted,
        row_labels=row_labels,
        n_risk_matrix=n_risk_matrix,
        aux_matrix=aux_matrix if any_aux else None,
        aux_kind=detected_aux_kind,
        interval_events_matrix=iv_matrix if any_iv else None,
        warnings=warnings,
    )
