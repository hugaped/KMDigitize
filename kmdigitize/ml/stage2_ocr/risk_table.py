"""Structured risk-table matrix parser supporting standard, parenthetical, interleaved-event, comma-thousands, redacted, and SAS tables."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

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
    row_merge_tol_px: float = 10.0,
) -> ParsedRiskTable:
    """Group OCR tokens inside the risk-table box into (arms x timepoints) rows and verify monotonicity.

    Handles:
    - Standard integer cells & comma-separated thousands ('17,662')
    - Inline parenthetical counts ('120 (14)')
    - Interleaved parenthetical interval events between x-ticks ('441  (4)  422  (5)  411', NEJM/Lancet/Stata)
    - Privacy-redacted small cells ('<10', '≤5', JAMA) flagged as None with warning
    - Non-risk decimal percentage rows ('27.3  51.8  57.8') rejected with warning
    """
    warnings: list[str] = []
    if not tokens or not tick_x_positions:
        return ParsedRiskTable(timepoints=list(tick_values), row_labels=[], n_risk_matrix=[], warnings=["Empty risk table"])

    # Drop obvious header tokens ("No. at Risk", "Number at risk", "No. of Events", "Patients at risk")
    header_re = re.compile(
        r"(no\.?\s*(at|of)\s*(risk|events)|numbers?\s+at\s+risk|patients?\s+at\s+risk|at\s+risk)",
        re.IGNORECASE,
    )
    filtered = [t for t in tokens if not header_re.search(t.text)]
    if not filtered:
        return ParsedRiskTable(timepoints=list(tick_values), row_labels=[], n_risk_matrix=[], warnings=["Only headers detected"])

    # Cluster tokens into horizontal rows by y-center
    filtered.sort(key=lambda t: t.cy)
    row_clusters: list[list[OCRToken]] = []
    for tok in filtered:
        if not row_clusters or abs(tok.cy - float(np.mean([x.cy for x in row_clusters[-1]]))) > row_merge_tol_px:
            row_clusters.append([tok])
        else:
            row_clusters[-1].append(tok)

    # Ensure ticks are sorted left-to-right
    order_t = np.argsort(np.asarray(tick_x_positions, dtype=np.float64))
    tick_xs = np.asarray(tick_x_positions, dtype=np.float64)[order_t]
    tick_vals_sorted = [float(tick_values[i]) for i in order_t]
    col_spacing = float(np.median(np.diff(tick_xs))) if len(tick_xs) >= 2 else 80.0
    max_col_dist = col_spacing * 0.45

    row_labels: list[str] = []
    n_risk_matrix: list[list[Optional[int]]] = []
    aux_matrix: list[list[Optional[int]]] = []
    iv_matrix: list[list[Optional[int]]] = []
    any_aux = False
    any_iv = False

    for cluster in row_clusters:
        cluster.sort(key=lambda t: t.cx)

        # Reject non-risk decimal rows (e.g., landmark survival/incidence % tables like '27.3  51.8  57.8')
        in_table_tokens = [t for t in cluster if t.cx >= panel_left_x - col_spacing * 0.35]
        n_decimal = sum(1 for t in in_table_tokens if _DECIMAL_RE.match(t.text.strip()))
        n_int_cells = sum(1 for t in in_table_tokens if parse_risk_cell(t.text)[0] is not None)
        if n_decimal >= 2 and n_decimal >= n_int_cells:
            warnings.append("Skipped non-risk decimal row (likely landmark percentage table)")
            continue

        label_parts: list[str] = []
        row_nr: list[Optional[int]] = [None] * len(tick_xs)
        row_aux: list[Optional[int]] = [None] * len(tick_xs)
        row_iv: list[Optional[int]] = [None] * max(0, len(tick_xs) - 1)
        redacted_notes: list[tuple[int, str]] = []

        for tok in cluster:
            # 1. Interleaved parenthetical interval events sitting midway between two x-ticks
            iv_val = parse_interleaved_event(tok.text)
            if iv_val is not None and len(tick_xs) >= 2 and tok.cx >= tick_xs[0]:
                placed_iv = False
                for j in range(len(tick_xs) - 1):
                    dx = tick_xs[j + 1] - tick_xs[j]
                    if dx > 1e-6 and (tick_xs[j] + 0.18 * dx) <= tok.cx <= (tick_xs[j + 1] - 0.18 * dx):
                        row_iv[j] = iv_val
                        any_iv = True
                        placed_iv = True
                        break
                if placed_iv:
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
                label_parts.append(tok.text.strip())

        if all(v is None for v in row_nr):
            continue  # Skip non-numeric stray row (e.g., wrapped label line with no counts)

        lbl = " ".join(label_parts).strip() or f"Arm {len(row_labels) + 1}"
        row_labels.append(lbl)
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

    return ParsedRiskTable(
        timepoints=tick_vals_sorted,
        row_labels=row_labels,
        n_risk_matrix=n_risk_matrix,
        aux_matrix=aux_matrix if any_aux else None,
        interval_events_matrix=iv_matrix if any_iv else None,
        warnings=warnings,
    )
