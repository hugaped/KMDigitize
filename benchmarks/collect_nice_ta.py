"""Discover public NICE Technology Appraisal committee papers / EAG PDFs for KM figure spot-checking."""

from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path

USER_AGENT = "KMDigitize-ResearchAudit/0.1 (University of Bristol; academic research)"

# Well-known mature oncology / cardiovascular NICE TAs with public committee papers
SAMPLE_TA_IDS = ["ta761", "ta812", "ta876", "ta902", "ta936"]


def fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def discover_ta_pdfs(ta_ids: list[str]) -> list[tuple[str, str, str]]:
    """Return list of (ta_id, link_text, absolute_pdf_url) from NICE /evidence pages."""
    hits: list[tuple[str, str, str]] = []
    link_re = re.compile(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
    for ta in ta_ids:
        url = f"https://www.nice.org.uk/guidance/{ta}/evidence"
        try:
            html = fetch_text(url)
        except Exception as exc:
            print(f"[{ta}] Could not fetch {url}: {exc}")
            continue
        for href, raw_label in link_re.findall(html):
            label = re.sub(r"<[^>]+>", "", raw_label)
            label = re.sub(r"\s+", " ", label).strip()
            if (
                "/documents/" in href.lower()
                or "/resources/" in href.lower()
                or "pdf" in href.lower()
            ) and (
                "committee" in label.lower()
                or "evaluation report" in label.lower()
                or "evidence review" in label.lower()
                or "external assessment" in label.lower()
                or "company submission" in label.lower()
            ):
                full_url = href if href.startswith("http") else f"https://www.nice.org.uk{href}"
                hits.append((ta, label, full_url))
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Find public NICE TA committee paper PDFs.")
    parser.add_argument("--ta-ids", nargs="+", default=SAMPLE_TA_IDS)
    parser.add_argument("--download-first", type=int, default=0, help="Download first N committee paper PDFs")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/nice_ta"))
    args = parser.parse_args()

    hits = discover_ta_pdfs(args.ta_ids)
    print(f"Found {len(hits)} public NICE TA evidence links:")
    for ta, label, url in hits[:25]:
        print(f"  [{ta}] {label} -> {url}")

    if args.download_first > 0 and hits:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for ta, label, url in hits[: args.download_first]:
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{ta}_{label[:40]}").strip("_")
            out_path = args.out_dir / f"{safe}.pdf"
            print(f"Downloading {url} -> {out_path} ...")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if data[:4] == b"%PDF":
                    out_path.write_bytes(data)
                    print(f"  Saved {len(data) / 1e6:.2f} MB")
                else:
                    print("  Skipped (not a PDF response)")
            except Exception as exc:
                print(f"  Failed: {exc}")


if __name__ == "__main__":
    main()
