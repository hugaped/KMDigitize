"""Structured risk-table matrix parser supporting standard, parenthetical, interleaved-event, comma-thousands, redacted, and SAS tables."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from kmdigitize.schema import BBox


# Supports plain integers ('84'), comma-thousands ('17,662'), and space-grouped thousands ('215 814', '1 030 088')
_INT_GRP = r"(?:\d{1,3}(?:[,\s]\d{3})+|\d+)"
_CELL_RE = re.compile(rf"^\s*({_INT_GRP})(?:\s*[\(\[]\s*({_INT_GRP})\s*[\)\]])?\s*$")
_CELL_CLIPPED_PAREN_RE = re.compile(rf"^\s*({_INT_GRP})\s*[\(\[]\s*({_INT_GRP})?\s*$")
_PARENS_ONLY_RE = re.compile(rf"^\s*\(\s*({_INT_GRP})\s*\)\s*$")
_DECIMAL_RE = re.compile(r"^\s*\d+\.\d+\s*%?\s*$")
_REDACTED_RE = re.compile(r"^\s*(?:<|<=|≤)\s*(\d+)\s*$")

# Upper safety bound for a single risk-table count (50 million exceeds any real clinical/national EHR cohort
# while blocking merged multi-column OCR glitches like 7,976,280,911,962 from triggering terabyte allocations).
MAX_PLAUSIBLE_RISK_COUNT = 50_000_000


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
    row_ys: Optional[list[float]] = None
    row_colors_rgb: Optional[list[Optional[tuple[int, int, int]]]] = None


def parse_risk_cell(text: str) -> tuple[Optional[int], Optional[int]]:
    """Parse '17,662', '215 814', '1 030 088', '-801869', '120 (14)', '171 (0', or '84' -> (n_risk, optional_aux_count)."""
    cleaned = text.strip().replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    cleaned = re.sub(r"[\u00a0\u2009\u202f]+", " ", cleaned)
    # Strip stray leading/trailing survminer tick-dash, '=' separator, or border punctuation ('-801869', '= 381', '| 248')
    cleaned = re.sub(r"^[\s\-–—|:;·•=]+", "", cleaned)
    cleaned = re.sub(r"[\s\-–—|:;·•=]+$", "", cleaned)
    m = _CELL_RE.match(cleaned)
    if m:
        n_risk = int(re.sub(r"[,\s]+", "", m.group(1)))
        aux = int(re.sub(r"[,\s]+", "", m.group(2))) if m.group(2) else None
        return n_risk, aux
    # Tolerate OCR-clipped trailing closing parenthesis (e.g. '171 (0' or '171 (')
    m2 = _CELL_CLIPPED_PAREN_RE.match(cleaned)
    if m2:
        n_risk = int(re.sub(r"[,\s]+", "", m2.group(1)))
        aux = int(re.sub(r"[,\s]+", "", m2.group(2))) if m2.group(2) else None
        return n_risk, aux
    return None, None


def parse_interleaved_event(text: str) -> Optional[int]:
    """Parse standalone parenthetical interval event count like '(4)' or '(43 999)'."""
    cleaned = text.strip().replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    cleaned = re.sub(r"[\u00a0\u2009\u202f]+", " ", cleaned)
    m = _PARENS_ONLY_RE.match(cleaned)
    if not m:
        return None
    return int(re.sub(r"[,\s]+", "", m.group(1)))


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
        # Merge OCR-split space-grouped thousands tokens on the same row (e.g. '215' + '814' or '1' + '030 088')
        # ONLY when the two tokens sit in the SAME X-tick column (never across distinct columns!).
        merged_cluster: list[OCRToken] = []
        i_tok = 0
        while i_tok < len(cluster):
            cur = cluster[i_tok]
            cur_s = cur.text.strip().replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
            if re.fullmatch(r"\d{1,3}", cur_s):
                comb_txt = cur_s
                comb_box = cur.box
                comb_conf = cur.confidence
                j_tok = i_tok + 1
                merged_any = False
                while j_tok < len(cluster):
                    nxt = cluster[j_tok]
                    nxt_s = re.sub(r"[\u00a0\u2009\u202f]+", " ", nxt.text.strip()).replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
                    gap_x = nxt.box.x1 - comb_box.x2
                    # Either same column (e.g. '215' + '814' from DBNet) OR detached leading prefix at col 0 ('1' + '030 088')
                    col_cur = int(np.argmin(np.abs(tick_xs - comb_box.x2)))
                    col_nxt = int(np.argmin(np.abs(tick_xs - nxt.cx)))
                    is_col0_prefix = (col_nxt == 0 and abs(tick_xs[0] - nxt.cx) <= max_col_dist and -4.0 <= gap_x <= 20.0)
                    same_col_tight = (
                        col_cur == col_nxt
                        and abs(nxt.cx - (0.5 * (comb_box.x1 + comb_box.x2))) < 0.45 * col_spacing
                        and -4.0 <= gap_x <= min(18.0, 0.20 * col_spacing)
                        and cur.cx >= panel_left_x - col_spacing * 0.45
                    )
                    if re.fullmatch(r"\d{3}(?:\s\d{3})*", nxt_s) and (same_col_tight or is_col0_prefix):
                        comb_txt = f"{comb_txt} {nxt_s}"
                        # Anchor merged box near nxt when merging a wide left-margin box ('1' in 7..114 + '030 088' in 118..218)
                        comb_box = (
                            nxt.box
                            if is_col0_prefix and comb_box.width > 2.0 * nxt.box.width
                            else BBox(
                                x1=min(comb_box.x1, nxt.box.x1),
                                y1=min(comb_box.y1, nxt.box.y1),
                                x2=max(comb_box.x2, nxt.box.x2),
                                y2=max(comb_box.y2, nxt.box.y2),
                            )
                        )
                        comb_conf = min(comb_conf, nxt.confidence)
                        j_tok += 1
                        merged_any = True
                    else:
                        break
                if merged_any:
                    merged_cluster.append(OCRToken(text=comb_txt, box=comb_box, confidence=comb_conf))
                    i_tok = j_tok
                    continue
            merged_cluster.append(cur)
            i_tok += 1
        cluster = merged_cluster
        row_text = " ".join(t.text.strip() for t in cluster)
        row_cy = float(np.mean([t.cy for t in cluster]))

        in_table_tokens = [t for t in cluster if t.cx >= panel_left_x - col_spacing * 0.45]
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

            # 3. Standard integer or inline parenthetical cell (also handle alpha+digit glue at col 0 like 'unvaccinated 13288' or 'Docetaxel group 174 (0)')
            nr, aux = parse_risk_cell(tok.text)
            if nr is None and tok.cx < tick_xs[0] + max_col_dist and tok.box.x2 >= tick_xs[0] - 0.35 * col_spacing:
                m_glue = re.match(
                    r"^(.*?[A-Za-z][A-Za-z\s\-_=:+/]*?)(\d{3,}(?:[,\s]\d{3})*(?:\s*[\(\[]\s*\d[\d,\s]*\s*[\)\]]?)?)\s*$",
                    tok.text.strip(),
                )
                if m_glue:
                    gl_lbl = m_glue.group(1).strip()
                    gl_nr, gl_aux = parse_risk_cell(m_glue.group(2))
                    if gl_nr is not None and gl_nr <= MAX_PLAUSIBLE_RISK_COUNT and row_nr[0] is None:
                        if gl_lbl and not risk_header_re.search(gl_lbl):
                            label_parts.append(gl_lbl)
                        row_nr[0] = gl_nr
                        if gl_aux is not None:
                            row_aux[0] = gl_aux
                            any_aux = True
                        continue
            # Do not treat a pure-integer arm label strictly left of panel_left_x (e.g. R survminer Strata '3', '4', '1', '2') as col 0!
            is_left_of_spine_label = (tok.box.x2 < panel_left_x - 3.0) and (tok.cx < tick_xs[0] - 0.25 * col_spacing)
            if nr is not None and not is_left_of_spine_label and tok.cx >= panel_left_x - col_spacing * 0.45:
                col_i = int(np.argmin(np.abs(tick_xs - tok.cx)))
                if abs(tick_xs[col_i] - tok.cx) <= max_col_dist:
                    if nr > MAX_PLAUSIBLE_RISK_COUNT:
                        warnings.append(
                            f"Ignored implausible OCR risk-table count ({nr:,}) at col {col_i} — check OCR"
                        )
                        continue
                    row_nr[col_i] = nr
                    if aux is not None and aux <= MAX_PLAUSIBLE_RISK_COUNT:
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

    # Drop stray sparse/orphan noise/header rows when >= 2 substantive multi-column arm rows exist:
    # (e.g. a 1-2 cell footer/caption row missing N0 or starting at N0=0 like '[0, None, None, None, 1]')
    substantive_idx = [
        i
        for i, r in enumerate(n_risk_matrix)
        if sum(v is not None for v in r) >= 3 and r[0] is not None and int(r[0]) > 0
    ]
    if len(substantive_idx) >= 2:
        med_valid = float(np.median([sum(v is not None for v in n_risk_matrix[i]) for i in substantive_idx]))
        max_sub_n0 = max(int(n_risk_matrix[i][0] or 0) for i in substantive_idx)
        keep_idx: list[int] = []
        for i, r in enumerate(n_risk_matrix):
            n_val = sum(v is not None for v in r)
            if n_val <= 1:
                continue
            bad_n0 = r[0] is None or int(r[0]) <= 0
            if bad_n0 and (
                n_val <= 2
                or (
                    n_val < max(3.0, 0.35 * med_valid)
                    and max((int(v) for v in r if v is not None), default=0) > max(100, 10 * max_sub_n0)
                )
            ):
                warnings.append(f"Dropped sparse orphan risk-table row '{row_labels[i]}' (missing/zero N0, {n_val} cells)")
                continue
            keep_idx.append(i)
        if len(keep_idx) < len(n_risk_matrix):
            row_labels = [row_labels[i] for i in keep_idx]
            row_ys = [row_ys[i] for i in keep_idx]
            n_risk_matrix = [n_risk_matrix[i] for i in keep_idx]
            aux_matrix = [aux_matrix[i] for i in keep_idx]
            iv_matrix = [iv_matrix[i] for i in keep_idx]
    else:
        substantive = [sum(v is not None for v in r) >= 3 for r in n_risk_matrix]
        if sum(substantive) >= 2 and any(sum(v is not None for v in r) <= 1 for r in n_risk_matrix):
            keep_idx = [i for i, r in enumerate(n_risk_matrix) if sum(v is not None for v in r) >= 2]
            row_labels = [row_labels[i] for i in keep_idx]
            row_ys = [row_ys[i] for i in keep_idx]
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
        row_ys=row_ys if row_ys else None,
    )


def _eval_survival_step(times: np.ndarray, surv: np.ndarray, t_query: float) -> float:
    """Right-continuous step-function evaluation of normalized survival S(t) in [0, 1]."""
    if times.size == 0 or surv.size == 0:
        return 1.0
    idx = int(np.searchsorted(times, t_query, side="right")) - 1
    if idx < 0:
        return float(surv[0])
    return float(surv[min(idx, surv.size - 1)])


def sanitize_risk_row_with_curve(
    risk_times: list[float],
    n_risk_row: list[Optional[int]],
    curve_times: np.ndarray,
    curve_survival: np.ndarray,
    arm_label: str = "",
    surv_tol: float = 0.08,
) -> tuple[list[Optional[int]], list[str]]:
    """Detect and redact mathematically impossible interior risk-table OCR cells using KM invariants.

    Uses two exact Kaplan-Meier theorems (no dataset-specific heuristics):
    1. Non-increasing risk counts: n(t_0) >= n(t_1) >= ... >= n(t_m) >= 0.
       When an interior OCR misread breaks monotonicity (e.g. '5057, 4848, 4564, 433, 2096, 3572, 1522'),
       computes the optimal Longest Non-Increasing Subsequence anchored at n(t_0), breaking length ties
       by agreement with the KM survival upper bound n(t_0) * S(t_k) / S(t_0).
    2. Exact KM survival-ratio envelope: for any t_a < t_b, n(t_b) <= n(t_a) * S(t_b) / S(t_a).
       An interior cell n(t_k) strictly between mutually consistent neighbors (n_prev, n_next) that
       violates either the upper or lower KM envelope (beyond generous digitization tolerance ``surv_tol``)
       is redacted to ``None`` so Stage 4 bridges smoothly across the corrupted cell using the curve.

    Never modifies N0 (index 0) and always emits an explicit warning for every redacted cell.
    """
    out: list[Optional[int]] = [int(v) if v is not None else None for v in n_risk_row]
    warnings: list[str] = []
    valid = [(i, float(risk_times[i]), int(v)) for i, v in enumerate(out) if v is not None and i < len(risk_times)]
    if len(valid) < 3:
        return out, warnings

    n0 = valid[0][2]
    if n0 <= 0:
        return out, warnings

    t_arr = np.asarray(curve_times, dtype=np.float64)
    s_arr = np.asarray(curve_survival, dtype=np.float64)
    s0 = max(0.05, _eval_survival_step(t_arr, s_arr, valid[0][1]))
    s_at = {i: _eval_survival_step(t_arr, s_arr, ti) for i, ti, _ in valid}

    # Guard: if N0 itself is strictly smaller than the next cell (e.g. clipped leading digit on N0),
    # do not wipe the rest of the row — emit a warning and return unchanged.
    if valid[1][2] > n0 and (len(valid) >= 3 and valid[2][2] <= valid[1][2]):
        return out, warnings

    # 1. Resolve strict monotonicity violations via Longest Non-Increasing Subsequence anchored at valid[0]
    has_non_mono = any(valid[j][2] > valid[j - 1][2] for j in range(1, len(valid)))
    if has_non_mono:
        m = len(valid)
        t_span_rt = max(valid[-1][1] - valid[0][1], 1e-6)
        # dp[j] = (length, -cost, prev_idx) for non-increasing subsequence starting at 0 and ending at j
        # Cost combines KM upper-bound excess + normalized Dirichlet attrition roughness sum((dn/n0)^2 / (dt/t_span))
        dp: list[tuple[int, float, int]] = [(-1, -1e18, -1)] * m
        dp[0] = (1, 0.0, -1)
        for j in range(1, m):
            idx_j, tj, nj = valid[j]
            if nj > n0:
                continue
            # Strong penalty when nj exceeds the KM upper bound n0 * S(t_j)/S(t_0)
            km_upper = n0 * min(1.0, (min(1.0, s_at[idx_j] + surv_tol) / s0))
            over_pen = 10.0 * max(0.0, (float(nj) - km_upper) / max(float(n0), 1.0))
            best = (-1, -1e18, -1)
            for p in range(j):
                if dp[p][0] <= 0:
                    continue
                if valid[p][2] >= nj:
                    dn_norm = float(valid[p][2] - nj) / max(float(n0), 1.0)
                    smooth_pen = dn_norm * dn_norm
                    cand = (dp[p][0] + 1, dp[p][1] - over_pen - smooth_pen, p)
                    if cand[:2] > best[:2]:
                        best = cand
            dp[j] = best

        # Pick best ending state
        end_j = max(range(m), key=lambda j: dp[j][:2])
        keep_pos: set[int] = set()
        cur = end_j
        while cur >= 0:
            keep_pos.add(cur)
            cur = dp[cur][2]

        # Only apply if at least 2 valid cells remain and we dropped strictly fewer than half the interior cells
        n_dropped = m - len(keep_pos)
        if len(keep_pos) >= 2 and 0 < n_dropped <= max(1, (m - 1) // 2):
            for pos, (col_i, ti, val_i) in enumerate(valid):
                if pos > 0 and pos not in keep_pos:
                    out[col_i] = None
                    lbl_txt = f"Arm '{arm_label}': " if arm_label else ""
                    prev_kept = next((valid[p][2] for p in range(pos - 1, -1, -1) if p in keep_pos), None)
                    next_kept = next((valid[p][2] for p in range(pos + 1, m) if p in keep_pos), None)
                    if prev_kept is not None and val_i > prev_kept:
                        warnings.append(
                            f"{lbl_txt}ignored non-monotonic risk-table spike ({prev_kept} -> {val_i} at t={ti:g}) — verify in Risk Table."
                        )
                    elif prev_kept is not None and next_kept is not None and val_i < next_kept:
                        warnings.append(
                            f"{lbl_txt}ignored single-cell risk-table dip ({prev_kept} -> {val_i} -> {next_kept} at t={ti:g}) — verify in Risk Table."
                        )
                    else:
                        warnings.append(
                            f"{lbl_txt}ignored non-monotonic OCR risk-table cell at t={ti:g} (value={val_i}) "
                            f"to preserve IPD reconstruction — verify in Risk Table."
                        )

    # 2. Isolated interior KM survival-ratio envelope check (only when surrounding neighbors agree with the curve!)
    if t_arr.size >= 2:
        t_c_lo = float(t_arr[0])
        t_c_hi = float(t_arr[-1])
        tol_n = max(5.0, 0.06 * float(n0))
        valid2 = [(i, float(risk_times[i]), int(v)) for i, v in enumerate(out) if v is not None and i < len(risk_times)]
        if len(valid2) >= 3:
            for pos in range(1, len(valid2) - 1):
                i_prev, t_prev, n_prev = valid2[pos - 1]
                i_cur, t_cur, n_cur = valid2[pos]
                i_next, t_next, n_next = valid2[pos + 1]
                # Only evaluate cells whose surrounding window lies inside the digitized curve span
                if t_prev < t_c_lo - 0.5 or t_next > t_c_hi + 0.5:
                    continue
                sp = _eval_survival_step(t_arr, s_arr, t_prev)
                sc = _eval_survival_step(t_arr, s_arr, t_cur)
                sn = _eval_survival_step(t_arr, s_arr, t_next)
                if sp <= 0.08:
                    continue
                # First confirm neighbors (prev, next) are themselves mutually KM-consistent!
                # (Protects against deleting valid RT cells when the digitized curve itself is badly calibrated.)
                pair_upper = float(n_prev) * min(1.0, min(1.0, sn + surv_tol) / max(0.05, sp - surv_tol)) + tol_n
                if float(n_next) > pair_upper:
                    continue
                # Now check whether interior cell n_cur violates EITHER KM envelope bound relative to its neighbors
                cur_upper = float(n_prev) * min(1.0, min(1.0, sc + surv_tol) / max(0.05, sp - surv_tol)) + tol_n
                cur_lower = (
                    float(n_next) * max(1.0, max(0.01, sc - surv_tol) / min(1.0, sn + surv_tol)) - tol_n
                    if (sn > 0.08 and n_next > 0)
                    else 0.0
                )
                if float(n_cur) > cur_upper or float(n_cur) < cur_lower:
                    out[i_cur] = None
                    lbl_txt = f"Arm '{arm_label}': " if arm_label else ""
                    warnings.append(
                        f"{lbl_txt}ignored KM-inconsistent OCR risk-table cell at t={t_cur:g} (value={n_cur}; "
                        f"expected [{max(0, int(round(cur_lower)))}..{int(round(cur_upper))}]) — verify in Risk Table."
                    )

    return out, warnings
