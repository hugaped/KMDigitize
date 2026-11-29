"""Fast specialty-stratified OA Kaplan-Meier figure collector using NCBI PMC E-utilities + Open-i."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

USER_AGENT = "Mozilla/5.0 (compatible; KMDigitize-ResearchAudit/0.1; University of Bristol)"

QUERY_PRESETS: dict[str, list[tuple[str, str, int]]] = {
    "domains": [
        ("orthopaedics", '("Kaplan-Meier"[Text Word]) AND (arthroplasty[Title] OR "joint replacement"[Title] OR "prosthesis survival"[Title/Abstract]) AND "open access"[filter]', 5),
        ("osteoporosis", '("Kaplan-Meier"[Text Word] OR "cumulative incidence"[Text Word]) AND (osteoporosis[Title/Abstract] OR "osteoporotic fracture"[Title/Abstract]) AND "open access"[filter]', 5),
        ("cardiology", '("Kaplan-Meier"[Text Word] OR "cumulative incidence"[Text Word]) AND ("heart failure"[Title] OR "atrial fibrillation"[Title] OR "myocardial infarction"[Title]) AND "at risk"[Text Word] AND "open access"[filter]', 4),
        ("transplant", '("Kaplan-Meier"[Text Word]) AND ("kidney transplant"[Title] OR "graft survival"[Title]) AND "open access"[filter]', 4),
        ("rheumatology", '("Kaplan-Meier"[Text Word]) AND ("rheumatoid arthritis"[Title] OR "psoriatic arthritis"[Title] OR "drug survival"[Title]) AND "open access"[filter]', 4),
        ("vaccine_id", '("Kaplan-Meier"[Text Word] OR "cumulative incidence"[Text Word]) AND ("vaccine efficacy"[Title/Abstract] OR "COVID-19 vaccine"[Title]) AND "open access"[filter]', 4),
    ],
    "expansion_65": [
        ("stata_soft", '("Kaplan-Meier"[Text Word]) AND ("Stata"[Text Word]) AND ("at risk"[Text Word]) AND "open access"[filter]', 6),
        ("sas_soft", '("Kaplan-Meier"[Text Word]) AND ("LIFETEST"[Text Word] OR "SAS"[Text Word]) AND ("at risk"[Text Word]) AND "open access"[filter]', 6),
        ("spss_soft", '("Kaplan-Meier"[Text Word]) AND ("SPSS"[Text Word]) AND ("log-rank"[Text Word]) AND "open access"[filter]', 5),
        ("prism_soft", '("Kaplan-Meier"[Text Word]) AND ("GraphPad Prism"[Text Word]) AND ("overall survival"[Title/Abstract]) AND "open access"[filter]', 5),
        ("top_rct", '("Kaplan-Meier"[Text Word] OR "cumulative incidence"[Text Word]) AND ("N Engl J Med"[Journal] OR "Lancet"[Journal] OR "JAMA"[Journal] OR "BMJ"[Journal]) AND ("hazard ratio"[Text Word]) AND "open access"[filter]', 6),
        ("haem_bmt", '("cumulative incidence"[Text Word]) AND ("hematopoietic"[Title/Abstract] OR "myeloma"[Title] OR "leukemia"[Title]) AND ("competing risk"[Text Word]) AND "open access"[filter]', 5),
        ("icu_sepsis", '("Kaplan-Meier"[Text Word]) AND ("28-day mortality"[Title/Abstract] OR "sepsis"[Title]) AND ("at risk"[Text Word]) AND "open access"[filter]', 5),
        ("neuro_stroke", '("Kaplan-Meier"[Text Word] OR "cumulative incidence"[Text Word]) AND ("stroke"[Title] OR "dementia"[Title] OR "Alzheimer"[Title]) AND "open access"[filter]', 5),
        ("nephro_ckd", '("Kaplan-Meier"[Text Word]) AND ("hemodialysis"[Title] OR "chronic kidney disease"[Title] OR "renal survival"[Title/Abstract]) AND "open access"[filter]', 5),
        ("hepato_gi", '("Kaplan-Meier"[Text Word]) AND ("cirrhosis"[Title] OR "liver transplantation"[Title] OR "hepatocellular"[Title]) AND ("at risk"[Text Word]) AND "open access"[filter]', 5),
        ("paeds_neonat", '("Kaplan-Meier"[Text Word]) AND ("pediatric"[Title] OR "children"[Title] OR "neonatal"[Title]) AND ("survival"[Title]) AND "open access"[filter]', 5),
        ("psych_relapse", '("Kaplan-Meier"[Text Word]) AND ("relapse"[Title] OR "remission"[Title]) AND ("depression"[Title] OR "schizophrenia"[Title] OR "bipolar"[Title]) AND "open access"[filter]', 5),
        ("landmark_split", '("Kaplan-Meier"[Text Word]) AND ("landmark analysis"[Title/Abstract]) AND ("at risk"[Text Word]) AND "open access"[filter]', 5),
        ("older_pre2012", '("Kaplan-Meier"[Text Word]) AND ("2005"[PDAT] : "2011"[PDAT]) AND ("log-rank"[Text Word]) AND "open access"[filter]', 5),
    ],
}

KM_CAPTION_RE = re.compile(
    r"(kaplan[\s\-–]+meier|cumulative incidence|survival curve|implant survival|prosthesis survival|graft survival|drug survival|fracture[\s\-–]+free|revision[\s\-–]+free|event[\s\-–]+free|overall survival|mortality|retention)",
    re.IGNORECASE,
)
EXCLUDE_RE = re.compile(
    r"(forest plot|consort|flow\s*diagram|prisma|heatmap|western blot|radiograph|x-ray|mri|histolog|box\s*plot|scatter\s*plot)",
    re.IGNORECASE,
)


def _http_get(url: str, timeout: int = 18) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def esearch_pmc(term: str, retmax: int = 20) -> list[str]:
    params = urllib.parse.urlencode(
        {"db": "pmc", "term": term, "retmax": str(retmax), "retmode": "json", "sort": "relevance"}
    )
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"
    data = json.loads(_http_get(url).decode("utf-8"))
    return [f"PMC{pid}" for pid in data.get("esearchresult", {}).get("idlist", [])]


def fetch_pmc_xml(pmcid: str) -> Optional[ET.Element]:
    num_id = pmcid.replace("PMC", "")
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={num_id}&retmode=xml"
    try:
        return ET.fromstring(_http_get(url, timeout=20))
    except Exception:
        return None


def extract_km_figs(root: ET.Element) -> tuple[str, str, str, list[tuple[str, str, str]]]:
    """Return (journal, year, article_title, [(fig_id, href, caption), ...])."""
    journal = ""
    year = ""
    title = ""
    for el in root.iter():
        if el.tag.endswith("journal-title") and not journal:
            journal = "".join(el.itertext()).strip()
        elif el.tag.endswith("article-title") and not title:
            title = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
        elif el.tag.endswith("pub-date") and not year:
            yr = el.find("year")
            if yr is not None and yr.text:
                year = yr.text.strip()

    figs: list[tuple[str, str, str]] = []
    for fig in root.iter():
        if not fig.tag.endswith("fig"):
            continue
        fig_id = fig.attrib.get("id", "fig")
        cap_parts = []
        for el in fig.iter():
            if el.tag.endswith(("label", "title", "p")):
                t = "".join(el.itertext()).strip()
                if t:
                    cap_parts.append(t)
        caption = re.sub(r"\s+", " ", " ".join(cap_parts)).strip()
        if not KM_CAPTION_RE.search(caption):
            continue
        if EXCLUDE_RE.search(caption) and not re.search(r"kaplan[\s\-–]+meier", caption, re.IGNORECASE):
            continue

        href = ""
        for el in fig.iter():
            if el.tag.endswith("graphic"):
                for k, v in el.attrib.items():
                    if k.endswith("href"):
                        href = v
                        break
                if href:
                    break
        if href:
            figs.append((fig_id, href, caption[:600]))
    return journal, year, title, figs


def download_via_openi_or_pmc(pmcid: str, href: str, out_base: Path) -> Optional[tuple[Path, str]]:
    """Fetch figure image via exact CDN URL parsed from the PMC article page."""
    stem = re.sub(r"\.(jpg|jpeg|png|tif|tiff|gif)$", "", href, flags=re.IGNORECASE)
    try:
        html = _http_get(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/", timeout=15).decode(
            "utf-8", errors="ignore"
        )
        cdn_urls = re.findall(
            r"https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^\s\"'<>]+\.(?:jpg|jpeg|png)",
            html,
            flags=re.IGNORECASE,
        )
        # Prefer URL matching the exact XML graphic href stem
        matching = [u for u in cdn_urls if stem.lower() in u.lower()]
        for url in matching[:3]:
            raw = _http_get(url, timeout=15)
            if raw[:3] == b"\xff\xd8\xff":
                p = out_base.with_suffix(".jpg")
                p.write_bytes(raw)
                return p, url
            if raw[:8] == b"\x89PNG\r\n\x1a\n":
                p = out_base.with_suffix(".png")
                p.write_bytes(raw)
                return p, url
    except Exception:
        pass
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect specialty-stratified OA KM figures via NCBI PMC.")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/pmc_domains"))
    parser.add_argument("--preset", choices=list(QUERY_PRESETS.keys()), default="domains")
    parser.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    img_dir = args.out_dir / "images"
    if args.clean and img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen: set[str] = set()
    for mf in args.exclude_manifest:
        if mf.exists():
            with mf.open("r", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    pid = r.get("pmcid", "").strip()
                    if pid:
                        seen.add(pid)

    for domain, query, target_n in QUERY_PRESETS[args.preset]:
        print(f"[{domain}] Searching NCBI PMC...", flush=True)
        try:
            pmcids = esearch_pmc(query, retmax=18)
        except Exception as exc:
            print(f"  esearch failed: {exc}", flush=True)
            continue

        got = 0
        for pmcid in pmcids:
            if got >= target_n:
                break
            if pmcid in seen:
                continue
            seen.add(pmcid)

            root = fetch_pmc_xml(pmcid)
            if root is None:
                continue
            journal, year, title, figs = extract_km_figs(root)
            if not figs:
                continue

            fig_id, href, caption = figs[0]
            out_base = img_dir / f"{domain}_{pmcid}_{re.sub(r'[^A-Za-z0-9_-]', '', fig_id)[:12]}"
            dl = download_via_openi_or_pmc(pmcid, href, out_base)
            if dl is None:
                continue
            saved_path, img_url = dl
            rows.append(
                {
                    "file": saved_path.name,
                    "domain": domain,
                    "pmcid": pmcid,
                    "year": year,
                    "journal": journal,
                    "img_url": img_url,
                    "article_title": title[:200],
                    "caption": caption,
                }
            )
            got += 1
            print(f"  + {saved_path.name} ({journal}, {year})", flush=True)
            time.sleep(0.35)

    manifest = args.out_dir / "manifest.csv"
    if rows:
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Done! Collected {len(rows)} specialty KM figures -> {manifest}", flush=True)


if __name__ == "__main__":
    main()
