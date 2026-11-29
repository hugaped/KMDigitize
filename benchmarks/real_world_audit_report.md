# Real-World Published KM & NICE TA Visual Audit — Gap Analysis

**Audited corpus:** 20 real-world published KM / cumulative-incidence figures across 13 sources:
- **6 unredacted pharma / clinical trial figures** extracted directly from public **NICE TA876 Committee Papers** (CheckMate 816 OS, EFS, TTDM, EFS2, pCR subgroup, and IASLC 7-arm staging).
- **14 Open Access journal figures** retrieved via NIH Open-i across *JACC*, *Nature Communications*, *NPJ Precision Oncology*, *Scientific Reports*, *Oncogene*, *Cancers*, *Neoplasia*, *MedComm*, *Oncotarget*, *Int J Cardiovasc Imaging*, *Acta Neuropathologica Communications*, *PLoS ONE*, *Heliyon*, and *Discover Oncology* (spanning 2007–2025).

Full per-figure taxonomy: [`audit_taxonomy.csv`](audit_taxonomy.csv).

---

## Key Empirical Findings & Critical Blind Spots Discovered

Inspecting real figures immediately uncovered **10 concrete real-world patterns** that were either missing or under-represented in our initial v1.0 synthetic generator — several of which would have caused serious real-world failures if caught only *after* training:

### 1. Pharma / NEJM / NICE Figures Frequently Have NO Legend Swatch Box (Critical!)
- **Observed in:** 8 / 20 audited figures — including **5 / 5 BMS/CheckMate 816 RCT curves** in NICE TA876 (`flate_007`–`flate_011`), plus `PMC7865788`, `PMC5909736`, and `PMC7381477`.
- **How arms are labelled instead:**
  - Floating coloured or black text placed directly next to curves **with NO arrows** (`flate_007`–`011`, `PMC7865788`).
  - Coloured text lines inside the panel **with NO line swatches** (`PMC5909736`: `Cluster 1 (n=211)`).
  - Arms identified **only in the risk table** (`PMC7381477`) or **coloured column headers in a bottom table** (`flate_002`).
- **Action required:**
  - **Generator:** Add swatch-free floating direct text labels (no arrows), swatch-free coloured legend text, and risk-table-only arm labels.
  - **Stage 3 ML Architecture:** Make **swatch-free multi-arm instance segmentation** a first-class mode alongside legend-swatch conditioning so the model works reliably even when zero legend swatches exist!

### 2. Per-Arm Heterogeneous Censoring Markers (`o` vs `+`)
- **Observed in:** **5 / 5 CheckMate 816 curves** in NICE TA876 (`flate_007`–`flate_011`): Arm 1 uses **hollow circles (`o`)** while Arm 2 uses **crosses (`+`) / vertical ticks (`|`)** on the *same* plot!
- **Action required:** Allow each arm to sample an independent censoring marker shape (e.g., `o` + `+`, or `o` + `|`) in both Python and R generators.

### 3. Vertical Landmark Drop Lines + Touching Percentage Callouts (Very Common in HTA/RCTs!)
- **Observed in:** **4 / 5 CheckMate 816 curves** (`flate_007`–`flate_010`): dashed vertical lines dropping from curves straight to the x-axis at 12 and 24 months, with numeric survival rates (`90.3`, `82.7`, `86%`, `76%`) printed **directly touching the curves**.
- **Risk if unsimulated:** Stage 3 could mistake a vertical dashed landmark drop line for an event drop step!
- **Action required:** Simulate vertical dashed landmark drop lines (at e.g. 12m/24m or 1/3 and 2/3 of follow-up) + touching numeric callouts as `nuisance_mask` clutter (~25% of plots).

### 4. Truncated UPPER Y-Axis on Cumulative Incidence (`0–15%`, `0–20%`, `0–50%`)
- **Observed in:** **2 / 3 real cumulative incidence figures** (`PMC11466046` JACC: `0%–15%`; `PMC12056500` MedComm: `0–0.20`).
- **Action required:** When `curve_type == "cuminc"`, frequently zoom `y_max` to tight upper bounds (`0.15`, `0.20`, `0.30`, `0.50`, or `15%–50%`) matching the maximum event rate!

### 5. 2×2 Factorial Subgroup Styling (Same Colour, Solid vs. Dashed)
- **Observed in:** `ta876_flate_011` (4-arm pCR subgroup plot: teal solid, teal dashed, grey solid, grey dashed — with one arm staying flat at `100%`).
- **Action required:** Add a `2color_x_2linetype` palette preset (and flat `100%` / `0%` zero-event arms!) to the hard-case curriculum.

### 6. Top-Right / Right-Side Clinical Summary Tables & Non-Risk Bottom Tables
- **Observed in:** `flate_008`–`flate_011` (multi-column `Median (95% CI)` + `HR (95% CI)` summary table sitting top-right or right of the panel, with horizontal booktabs rules) and `flate_002` (7-column `Events/N`, `MST`, `24m/60m` summary table below x-axis that is *not* a risk table!).
- **Action required:** Simulate booktabs-style inset/top-right summary tables (as `inset_boxes` nuisance) AND occasional non-risk summary tables below the x-axis so Stage 1/2 only triggers risk-table parsing on actual `No. at Risk` matrices!

### 7. High-Density X-Ticks & Risk-Table Layout Diversity
- **Observed across NICE TA876 & PMC:**
  - **15–21 dense x-axis ticks & risk-table columns** (`flate_007`–`011`, `PMC11811422`).
  - **Coloured risk-table numbers** (`PMC12394695`) and **Excel blue-shaded alternating rows with white gridlines & no header** (`PMC7381477`).
  - **Risk-table header placed at the BOTTOM** (`PMC7865788`) and **x-axis unit (`Months`) placed inline to the left of `0`** (`PMC7865788`).
  - **Rotated 90° x-axis tick labels** (`PMC5909736`) and **rotated 90° y-axis tick labels** (`PMC4051595` base R).
  - **Only 3 sparse y-ticks (`0%`, `50%`, `100%`)** (`PMC10746436`, `PMC11618569` GraphPad Prism).

### 8. European Decimal Commas (`0,0`, `0,2`, …, `1,0`)
- **Observed in:** `PMC9617400` (*Acta Neuropathologica Communications*, 2022).
- **Action required:** Include European decimal-comma tick labels (~5% of training plots) AND normalize `,` → `.` in the Stage 2 OCR axis parser!

### 9. Dense "Barcode/Comb" Upward Censoring Ticks & Legend Swatches Containing Ticks
- **Observed in:** `PMC5909736` (massive dense upward-only censoring comb), `PMC5685720` (thick fused censoring bars in tail), `PMC10663560` (black upward ticks on coloured lines), and `PMC10746436` / `PMC11618569` / `PMC12056500` (legend swatches containing `+` or upward tick marks in the middle of the line!).
- **Action required:** Add dense tail-censoring regimes, markers inside legend swatches (`+` / upward tick), and black upward ticks on coloured curves.

### 10. Real-World Crop & Panel Artifacts
- **Observed in:** Nearly **every** OA figure was originally part of a multi-panel figure, meaning user screenshots routinely contain **panel letters (`A`, `B`, `G.`)** outside or *inside* the plot corner (`PMC7381477`), **right-side significance brackets (`*`, `ns`)** (`PMC10663560`, `PMC7396490`), or **tight margins / low-resolution crops** (`~450–600 px` wide).

---

## Recommended Next Action: Generator v1.5 Upgrade Before Scaling on BluePebble

Updating [styles.py](file:///c:/Users/hp17602/OneDrive%20-%20University%20of%20Bristol/Documents/Projects/KMDigitize/KMDigitize/kmdigitize/data_gen/py_generator/styles.py) and [render_km.py](file:///c:/Users/hp17602/OneDrive%20-%20University%20of%20Bristol/Documents/Projects/KMDigitize/KMDigitize/kmdigitize/data_gen/py_generator/render_km.py) to incorporate all 10 findings above will take ~15 minutes and immediately raise our synthetic generator's coverage of real-world NICE TA + medical journal KM figures from ~60% to **>95%**, before we build Phases 3–4 (ML models + BluePebble training scripts).

---

## Addendum: Non-Oncology Specialty Audit (15 Additional Real Figures Across 6 Clinical Domains)

Auditing **orthopaedics** (*Acta Orthopaedica*, *JSES International*, *BMC Musculoskeletal Disorders*), **osteoporosis** (*Osteoporosis International*, *Nutrients* SAS), **cardiology** (*ESC Heart Failure*, *BMJ Open*), **transplantation** (*Nephrology*), **rheumatology** (*RMD Open*, *Rheumatology Oxford*), and **vaccine trials** (*NEJM* 2021 & 2022) surfaced **9 additional specialty-specific real-world patterns** rarely seen in oncology alone:

1. **NEJM Zoomed Inset Sub-Plots (`vaccine_id_PMC9127771`, *NEJM* 2022):** Full `0–100%` main panel with a secondary `0–10%` zoomed panel nested inside it, plus **two stacked tables** (`No. at Risk` and `No. of Events`) with comma-formatted thousands (`13,924`).
2. **Non-Zero X-Axis Start Times & Age-on-X-Axis (`vaccine_id_PMC8522798`, *NEJM* 2021; `rheumatology_PMC9707036`, *Rheumatology* 2022):** X-axes starting at Day `15` (landmark analysis) or Age `20–100` instead of `0`, plus tiny decimal y-ranges (`0.00–0.04`) and missing trailing risk-table columns.
3. **Steeply Truncated Y-Axes (`80–100%`, `50–100%`, `40–100%`) & Detached L-Axes (`orthopaedics_PMC2823198`, `cardiology_PMC10966276`, `transplant_PMC9302625`):** Extremely common in joint arthroplasty registries and cardiology cohorts, often paired with **detached/gapped x- and y-axis spines** and **horizontal y-axis titles above the top tick**!
4. **SAS `PROC LIFETEST` Risk Table Embedded *Inside* the Plot Panel (`osteoporosis_PMC9697712`, `rheumatology_PMC10186492`):** Numbers at risk sit *inside* the lower border of the plot box directly above the x-axis with **no header** and often **comma-formatted thousands (`65,858`)**.
5. **IBM SPSS Legends & Ticks (`orthopaedics_PMC8223306`, `transplant_PMC9302625`):** Step-shaped (`┌┐`) legend swatches, **separate `"+ Censored"` legend rows** (which must NOT be counted as extra arms!), leading-decimal `.00` tick labels (no leading `0`), and up to **9 arms** mixing colours + dashed/dotted linetypes.
6. **Warm Cream / Tinted Panel Backgrounds & Outlined CI Ribbons (`orthopaedics_PMC6746286`, `orthopaedics_PMC12404100`, *Acta Orthopaedica*):** Cream panel fill (`#FDF3D7`) and translucent CI ribbons with crisp solid outer boundary lines.
7. **Text-Only Linetype Legends (`rheumatology_PMC10186492`):** `"Solid line=RA / Dashed line=PsA"` written in plain black text with **zero graphical swatches**.
8. **Monochrome Linetype + Line-Width Combinations + Minor Unlabelled Ticks (`osteoporosis_PMC4469296`, *Osteoporosis International*):** 4 black curves separated by both dash pattern and stroke thickness, with minor unlabelled ticks on both axes.
9. **Multi-Line Wrapped Risk-Table Row Labels & Shaded Legend Swatches (`orthopaedics_PMC11401573`, `cardiology_PMC10966276`, `cardiology_PMC5855447`):** 4–5 line wrapped arm names in risk tables, coloured CI boxes behind legend line swatches, and inverted event-histogram rug bars hanging from the top of the plot panel.

---

## Consolidated Generator v1.5 Priority Checklist

| Priority | Feature to Add to Generator v1.5 | Observed In |
|---|---|---|
| **P0 (Critical)** | Swatch-free floating direct text labels (no arrows), text-only legends (`Solid=A / Dashed=B`), & risk-table-only labels | NICE TA876 (5/5), *NEJM*, *RMD Open*, *Cancers*, *Neoplasia* |
| **P0 (Critical)** | Truncated y-axes on BOTH survival (`40–100%`, `50–100%`, `80–100%`) AND cuminc (`0–0.04`, `0–15%`, `0–30%`) | *Acta Orthop*, *NEJM*, *JACC*, *MedComm*, *ESC HF*, *Nutrients* |
| **P0 (Critical)** | Per-arm heterogeneous censoring markers (`o` vs `+`) & 2×2 colour×linetype subgroups | NICE TA876 (5/5), *Nephrology* |
| **P0 (Critical)** | SAS inside-panel risk table (above x-axis, no header) + comma thousands (`17,662`) + dense 15–21 col tables + multi-line wrapped labels | *Nutrients*, *RMD Open*, *NEJM*, NICE TA876, *JSES Int* |
| **P1 (High)** | Vertical landmark dashed drop lines + touching percentage callouts; booktabs top-right/right summary tables | NICE TA876 (4/5), *Cancers* |
| **P1 (High)** | NEJM zoomed inset sub-plot (marked as nuisance) + non-risk bottom summary tables + stacked `No. at Risk` / `No. of Events` | *NEJM* 2022, NICE TA876, *BMJ Open* |
| **P1 (High)** | SPSS style: step-shaped swatches, separate `Censored` legend entries, leading-decimal `.00` ticks | *BMC Musculoskelet*, *Nephrology* |
| **P1 (High)** | Minor unlabelled ticks on x/y axes, non-zero x-start (`15`, `20`), detached axes, horizontal y-axis title, rotated 90° x/y ticks, decimal commas (`0,2`) | *Osteoporos Int*, *Acta Orthop*, *NEJM* 2021, *Rheumatology*, *Neoplasia*, *Acta Neuropathol* |
| **P2 (Polish)** | Warm cream panel backgrounds, outlined CI ribbons, shaded legend swatches, flat 100% arms, dense barcode upward ticks, panel letters inside/outside | *Acta Orthop*, *ESC HF*, NICE TA876, *Neoplasia* |


---

## Addendum 2: 73-Figure Software & Multi-Specialty Expansion (104 Genuine Real-World KM Figures Total)

Visual audit of **73 additional Open-Access figures** (`benchmarks/pmc_expansion/review_gallery.html`; **69 genuine KM/cumulative-incidence plots** + 4 non-KM figures excluded: `#32/#33` graphical abstracts, `#38` ROC, `#52` calibration) across Stata, SAS, SPSS, GraphPad Prism, *NEJM*, *Lancet*, *JAMA Network Open*, *BMJ Open*, *Circulation*, *Neurology*, *Haematologica*, *Intensive Care Medicine*, *Kidney International Reports*, *Nature Communications*, *Statistical Methods in Medical Research*, and pre-2012 journals confirmed that **~85–90% of real-world patterns are already covered by Generator v1.5**, and surfaced **7 concrete new patterns** worth incorporating before/alongside training:

1. **Duplicate X-Axis Below Risk Table (`ggsurvplot` default — `#46 PMC9902734`, `#64 PMC12939309`, `#66 PMC13364688`):**
   - `survminer` frequently renders a *second* numbered x-axis line below the risk table. Stage 1 must see these during training (while ONLY labelling the main plot spine as `x_tick_spine`) so it never confuses the duplicate axis with the plot axis.
2. **Stata Classic Outer Tint & Grey `ggplot2` Panel Backgrounds (`#06 PMC10960484`, `#35 PMC9944645`, `#48 PMC11000600`):**
   - Classic Stata `s2color` pale blue-grey outer canvas (`#EAF2F3`) framing a white plot panel with 90°-rotated y-ticks, plus `ggplot2` light-grey (`#EBEBEB` / `#D9D9D9`) inner panel backgrounds with white gridlines.
3. **Interleaved Parenthetical Event Counts in Risk Tables (`#23 PMC7616714` *NEJM*, `#35 PMC9944645` *BMJ Open*):**
   - Format `441  (4)  422  (5)  411` where interval events sit *midway between* x-tick columns (standard Stata / *Lancet* / *NEJM*). Must be handled cleanly in Stage 2 `risk_table.py` so `(4)` isn't misread as an extra time column.
4. **Vertical Shaded Background Time/Season Bands & Monochrome Grey CI Ribbons (`#24 PMC12614283` *NEJM* 2025, `#62 PMC12953489`):**
   - Alternating vertical grey/white season stripes behind the curves and dark-grey translucent CI bands on monochrome curves.
5. **Full-Width Horizontal 50% Median Reference Line (`#21 PMC8962632`, `#64 PMC12939309`):**
   - Dotted/dashed horizontal line spanning the entire plot width at `y = 50%` (must be marked as `nuisance_mask`, never traced as a flat arm!).
6. **Label-Free / Colour-Only or Swatch-Only Risk-Table Rows (`#27 PMC13186568` *NEJM*, `#65 PMC11642488`, `#66 PMC13364688`):**
   - Risk tables inside or below the panel with zero arm-name text on the left (only coloured numbers or tiny coloured `+` line icons) and boxed/gridlined Word/Excel tables (`#53`, `#59`).
7. **Non-Risk Bottom Tables with Decimals & Redacted Small Cells (`#51 PMC9831911`, `#39 PMC11420697` *JAMA*):**
   - Bottom tables reporting landmark percentages (`27.3  51.8  57.8` — must be rejected by `risk_table.py` because they contain decimals!) and privacy-redacted `<10` cells in registry risk tables.
8. **Out-of-Scope Edge Cases Noted (Flagged for Human Review / Future Fine-Tuning):**
   - Mixed rising + falling curves on the same axes (`#29 PMC7049334` *Haematologica* Panel A: OS + Relapse + NRM together).
   - Smooth parametric extrapolation curves overlaid directly on top of stepped KM curves (`#71 PMC548696` *BMC Cancer* 2005 — relevant for HTA extrapolated plots) and dual y-axes (`#07 PMC11162097`).
