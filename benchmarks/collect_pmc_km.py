"""Fast collector for genuine Open Access Kaplan-Meier figures via NIH Open-i caption search."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

USER_AGENT = "Mozilla/5.0 (compatible; KMDigitize-ResearchAudit/0.1; University of Bristol)"

# Caption-only Open-i queries (fields=c guarantees caption match!)
PRESETS: dict[str, list[tuple[str, str, int]]] = {
    "default": [
        ("km_atrisk", "kaplan meier at risk", 10),
        ("km_os_pfs", "kaplan meier overall survival", 10),
        ("cuminc", "cumulative incidence at risk", 8),
        ("km_hazard", "kaplan meier hazard ratio", 8),
        ("km_general", "kaplan meier survival curve", 8),
    ],
    "clinical_domains": [
        ("ortho_implant", "kaplan meier arthroplasty", 5),
        ("ortho_revision", "kaplan meier revision", 4),
        ("osteoporosis", "kaplan meier fracture", 5),
        ("osteo_cuminc", "cumulative incidence fracture", 4),
        ("cardio_mace", "kaplan meier cardiovascular", 5),
        ("transplant", "kaplan meier graft", 5),
        ("vaccine_id", "cumulative incidence vaccine", 4),
        ("rheum_persist", "kaplan meier rheumatoid", 4),
    ],
    "expansion_65": [
        ("stata_style", "kaplan meier stata at risk", 7),
        ("sas_style", "kaplan meier proc lifetest OR hall wellner", 6),
        ("nejm_lancet_jama", "kaplan meier hazard ratio placebo at risk", 8),
        ("haem_bmt", "cumulative incidence relapse mortality", 6),
        ("icu_sepsis_28d", "kaplan meier 28-day mortality sepsis", 6),
        ("neuro_stroke", "kaplan meier stroke dementia", 6),
        ("nephro_ckd", "kaplan meier dialysis renal survival", 6),
        ("hepato_gi", "kaplan meier cirrhosis liver transplant", 6),
        ("paeds_neonat", "kaplan meier pediatric children survival", 5),
        ("psych_relapse", "kaplan meier time to relapse", 5),
        ("broken_axis_landmark", "kaplan meier landmark analysis", 6),
        ("monochrome_older", "kaplan meier log-rank dashed solid", 6),
        ("drug_persistence", "kaplan meier drug persistence discontinuation", 6),
    ],
}

MUST_MATCH_RE = re.compile(
    r"(kaplan[\s\-–]+meier|cumulative incidence|survival curve|implant survival|graft survival|drug survival|fracture[\s\-–]+free|revision[\s\-–]+free|overall survival|progression[\s\-–]+free|number at risk|no\.?\s+at\s+risk)",
    re.IGNORECASE,
)
EXCLUDE_RE = re.compile(
    r"(forest plot|consort|flow\s*diagram|heatmap|western blot|nomogram|roc curve|calibration curve|decision curve|box\s*plot|histolog|immunohistochem|mri|ct scan)",
    re.IGNORECASE,
)


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def search_openi_caption(query: str, m: int = 1, n: int = 40, caption_only: bool = False) -> list[dict]:
    params_dict = {"query": query, "m": str(m), "n": str(n), "it": "xg"}
    if caption_only:
        params_dict["fields"] = "c"
    params = urllib.parse.urlencode(params_dict)
    url = f"https://openi.nlm.nih.gov/api/search?{params}"
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            data = json.loads(_http_get(url, timeout=25).decode("utf-8"))
            return data.get("list", [])
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 + attempt)
    raise last_exc  # type: ignore[misc]


def download_image(url: str, out_base: Path) -> Optional[Path]:
    try:
        data = _http_get(url, timeout=15)
        if data[:3] == b"\xff\xd8\xff":
            p = out_base.with_suffix(".jpg")
            p.write_bytes(data)
            return p
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            p = out_base.with_suffix(".png")
            p.write_bytes(data)
            return p
    except Exception:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect genuine OA KM figures via NIH Open-i.")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/pmc_audit"))
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="default")
    parser.add_argument("--max-total", type=int, default=35)
    parser.add_argument("--exclude-manifest", action="append", type=Path, default=[], help="Skip PMC IDs already in prior manifests")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    img_dir = args.out_dir / "images"
    if args.clean and img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen_pmcids: set[str] = set()
    for mf in args.exclude_manifest:
        if mf.exists():
            with mf.open("r", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    pid = r.get("pmcid", "").strip()
                    if pid:
                        seen_pmcids.add(pid)
                        seen_pmcids.add(pid.replace("PMC", ""))

    for stratum, query, target_n in PRESETS[args.preset]:
        if len(rows) >= args.max_total:
            break
        print(f"[{stratum}] Querying Open-i captions: '{query}'", flush=True)
        try:
            items = search_openi_caption(query, m=1, n=30)
        except Exception as exc:
            print(f"  Query failed for {stratum}: {exc}", flush=True)
            continue

        collected = 0
        for item in items:
            if collected >= target_n or len(rows) >= args.max_total:
                break
            pmcid = str(item.get("pmcid", ""))
            if not pmcid or pmcid in seen_pmcids:
                continue

            img_obj = item.get("image") or {}
            caption = str(img_obj.get("caption", "")) if isinstance(img_obj, dict) else ""
            caption = re.sub(r"<[^>]+>", "", caption)
            caption = re.sub(r"\s+", " ", caption).strip()

            if not MUST_MATCH_RE.search(caption):
                continue
            if EXCLUDE_RE.search(caption) and not re.search(r"kaplan[\s\-–]+meier", caption, re.IGNORECASE):
                continue

            img_rel = item.get("imgLarge") or ""
            if not img_rel:
                continue
            img_url = img_rel if img_rel.startswith("http") else f"https://openi.nlm.nih.gov{img_rel}"

            seen_pmcids.add(pmcid)
            fig_id = re.sub(r"[^A-Za-z0-9_-]", "", str(item.get("uid", f"f{len(rows)}")))
            out_base = img_dir / f"{stratum}_{pmcid}_{fig_id[:16]}"
            saved = download_image(img_url, out_base)
            if saved is None:
                continue

            journal = str(item.get("journal_title", ""))
            jdate = item.get("journal_date")
            year = str(jdate.get("year", "")) if isinstance(jdate, dict) else ""
            title = str(item.get("title", ""))

            rows.append(
                {
                    "file": saved.name,
                    "stratum": stratum,
                    "pmcid": f"PMC{pmcid}" if not pmcid.startswith("PMC") else pmcid,
                    "year": year,
                    "journal": journal,
                    "img_url": img_url,
                    "article_title": title[:200],
                    "caption": caption[:600],
                }
            )
            collected += 1
            print(f"  + {saved.name} ({journal}, {year})", flush=True)
            time.sleep(0.08)

    manifest_path = args.out_dir / "manifest.csv"
    if rows:
        with manifest_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Done! Collected {len(rows)} genuine OA KM figures -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
