"""Structured risk-table matrix parser supporting standard, parenthetical, interleaved-event, comma-thousands, redacted, and SAS tables."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from kmdigitize.schema import BBox


_CELL_RE = re.compile(r"^\s*([\d,]+)(?:\s*[\(\[]\s*([\d,]+)\s*[\)\]])?\s*$")
_CELL_CLIPPED_PAREN_RE = re.compile(r"^\s*([\d,]+)\s*[\(\[]\s*([\d,]*)\s*$")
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
    """Parse '17,662', '120 (14)', '171 (0', or '84' -> (n_risk, optional_aux_count)."""
    cleaned = text.strip().replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    m = _CELL_RE.match(cleaned)
    if m:
        n_risk = int(m.group(1).replace(",", ""))
        aux = int(m.group(2).replace(",", "")) if m.group(2) else None
        return n_risk, aux
    # Tolerate OCR-clipped trailing closing parenthesis (e.g. '171 (0' or '171 (')
    m2 = _CELL_CLIPPED_PAREN_RE.match(cleaned)
    if m2:
        n_risk = int(m2.group(1).replace(",", ""))
        aux = int(m2.group(2).replace(",", "")) if m2.group(2) else None
        return n_risk, aux
    return None, None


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
        r"(no\.?\s*(?:at|t)\s*t?\s*risk|numbers?\s+at\s+risk|patients?\s+at\s+risk|subjects?\s+at\s+risk|"
        r"no\.?\s*of\s*patients?\b|\bat\s*risk\b|\batr[is]k\b)",
        re.IGNORECASE,
    )
    stop_section_re = re.compile(
        r"(no\.?\s*of\s*(events?|censored)|numbers?\s+of\s*(events?|censored)|"
        r"cumulative\s+(?:no\.?\s*of\s*)?(events?|censored|incidence))",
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
    skipped_inline_events = False

    for cluster in row_clusters:
        cluster.sort(key=lambda t: t.cx)
        row_text = " ".join(t.text.strip() for t in cluster)
        row_cy = float(np.mean([t.cy for t in cluster]))

        in_table_tokens = [t for t in cluster if t.cx >= panel_left_x - col_spacing * 0.35]
        n_int_cells = sum(1 for t in in_table_tokens if parse_risk_cell(t.text)[0] is not None)

        # Handle stacked "No. of Events" / "Cumulative Events" sub-tables vs per-arm interleaved event rows:
        # - A standalone section header (n_int_cells == 0) after risk rows starts a stacked sub-table -> stop cleanly.
        # - A numeric data row labeled 'Cumulative no. of events' (n_int_cells >= 2) inside a per-arm block
        #   (e.g. Arm header -> Cumulative events row -> No. at risk row) -> skip ONLY this row without breaking!
        if stop_section_re.search(row_text) and not risk_header_re.search(row_text):
            if n_int_cells >= 2:
                skipped_inline_events = True
                warnings.append(f"Skipped inline cumulative-events row ('{row_text[:48]}')")
                continue
            if n_risk_matrix:
                warnings.append(f"Stopped before stacked sub-table header ('{row_text}')")
                break
            continue

        # Drop standard "Number at risk" header row (even if 1 stray digit/0 noise token landed on it)
        if risk_header_re.search(row_text) and n_int_cells <= 1:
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

        # Skip strictly/predominantly INCREASING integer rows (unlabeled cumulative-events rows: e.g. 60, 160, 214, 295, 402!)
        valid_seq = [v for v in row_nr if v is not None]
        if len(valid_seq) >= 3:
            diffs_seq = [valid_seq[i + 1] - valid_seq[i] for i in range(len(valid_seq) - 1)]
            n_inc = sum(1 for d in diffs_seq if d > 0)
            n_dec = sum(1 for d in diffs_seq if d < 0)
            if n_inc >= 2 and n_dec == 0 and valid_seq[-1] > max(1, valid_seq[0]) * 1.5:
                skipped_inline_events = True
                warnings.append("Skipped monotonically increasing integer row (likely cumulative events)")
                continue

        # Prepend any pending wrapped label line directly above this numeric row
        # (allow wider vertical span when an inline cumulative-events row sat between arm title and No. at risk)
        max_pend_dist = (6.0 if skipped_inline_events else 2.6) * eff_tol
        prefix_frags = [frag for py, frag in pending_label_parts if (row_cy - py) <= max_pend_dist]
        pending_label_parts.clear()
        skipped_inline_events = False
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

    # Drop stray 1-cell noise/header rows when >= 2 substantive multi-column arm rows exist
    substantive = [sum(v is not None for v in r) >= 3 for r in n_risk_matrix]
    if sum(substantive) >= 2 and any(sum(v is not None for v in r) <= 1 for r in n_risk_matrix):
        keep_idx = [i for i, r in enumerate(n_risk_matrix) if sum(v is not None for v in r) >= 2]
        row_labels = [row_labels[i] for i in keep_idx]
        n_risk_matrix = [n_risk_matrix[i] for i in keep_idx]
        aux_matrix = [aux_matrix[i] for i in keep_idx]
        iv_matrix = [iv_matrix[i] for i in keep_idx]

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
