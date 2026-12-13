"""Download, verify (%PDF- magic bytes + SHA-256), and optionally chunk the 14 official SPECTRA-LHI CPG PDFs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "cpg_spectra" / "corpus_manifest.json"
DEFAULT_PDF_DIR = REPO_ROOT / "data" / "cpg_spectra" / "pdfs"
DEFAULT_REPORT_PATH = REPO_ROOT / "data" / "cpg_spectra" / "download_report.json"
DEFAULT_CHUNKS_PATH = REPO_ROOT / "data" / "cpg_spectra" / "local_cpg_chunks.json"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/xhtml+xml,text/html;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,ms;q=0.8",
}


class _AnchorHTMLParser(HTMLParser):
    """Lightweight HTML anchor extractor for fallback 'Muat Turun' / PDF links."""

    def __init__(self) -> None:
        super().__init__()
        self._in_a = False
        self._cur_href: Optional[str] = None
        self._cur_text: List[str] = []
        self.links: List[Tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            self._in_a = True
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            self._cur_href = attr_map.get("href") or ""
            self._cur_text = []

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._cur_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._in_a:
            if self._cur_href:
                self.links.append((self._cur_href.strip(), " ".join(" ".join(self._cur_text).split())))
            self._in_a = False
            self._cur_href = None
            self._cur_text = []


def has_pdf_magic_bytes(data: bytes) -> bool:
    """Return True strictly when bytes begin with PDF signature `%PDF-` (after optional leading whitespace)."""
    if not data:
        return False
    return data.lstrip()[:5] == b"%PDF-"


def is_valid_pdf_bytes(data: bytes, min_bytes: int = 1024) -> bool:
    """Verify both `%PDF-` magic header and minimum sane payload size."""
    return has_pdf_magic_bytes(data) and len(data) >= int(min_bytes)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_pdf_links_from_html(html: str, base_url: str) -> List[str]:
    """Extract and rank candidate PDF download URLs from an HTML landing page (e.g. moh.gov.my Muat Turun)."""
    parser = _AnchorHTMLParser()
    parser.feed(html or "")
    scored: List[Tuple[int, str]] = []
    seen = set()
    for href, text in parser.links:
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_url = urljoin(base_url, href)
        if abs_url in seen:
            continue
        seen.add(abs_url)
        href_l = abs_url.lower()
        text_l = text.lower()
        score = 0
        if ".pdf" in href_l:
            score += 5
        if any(k in text_l for k in ("muat turun", "download", "pdf", "garis panduan", "cpg", "full text")):
            score += 3
        if "nsptb" in href_l or "tuberculosis" in href_l or "pelan" in href_l:
            score += 2
        if score > 0:
            scored.append((score, abs_url))
    scored.sort(key=lambda pair: -pair[0])
    return [url for _, url in scored]


def _fetch_pdf_candidate(
    session: requests.Session,
    url: str,
    timeout: int = 30,
    retries: int = 2,
) -> Tuple[Optional[bytes], str, int]:
    """Attempt downloading a PDF URL with retries; returns (pdf_bytes_or_none, note, http_status)."""
    last_err = ""
    last_status = 0
    for attempt in range(retries):
        try:
            resp = session.get(url, headers=DEFAULT_HEADERS, timeout=timeout, allow_redirects=True)
            last_status = int(resp.status_code)
            if resp.status_code == 200:
                content = resp.content or b""
                if is_valid_pdf_bytes(content):
                    return content, "ok", last_status
                ctype = resp.headers.get("Content-Type", "")
                last_err = f"Non-PDF response (HTTP 200, Content-Type={ctype}, missing %PDF- header)"
            else:
                last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        if attempt + 1 < retries:
            time.sleep(0.8 * (attempt + 1))
    return None, last_err, last_status


def download_corpus_item(
    entry: Dict[str, Any],
    pdf_dir: Path,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
    force: bool = False,
) -> Dict[str, Any]:
    """Download one CPG document or validate an existing manual drop-in PDF inside `pdf_dir`."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    doc_id = str(entry["id"])
    filename = str(entry.get("filename") or f"{doc_id}.pdf")
    dest_path = pdf_dir / filename

    if not force and dest_path.is_file():
        existing_bytes = dest_path.read_bytes()
        if is_valid_pdf_bytes(existing_bytes):
            return {
                "id": doc_id,
                "title": entry["title"],
                "status": "EXISTING_VERIFIED",
                "file_path": str(dest_path),
                "size_bytes": len(existing_bytes),
                "sha256": sha256_bytes(existing_bytes),
                "url": entry["url"],
                "resolved_url": entry["url"],
                "note": "Verified existing local PDF (%PDF- magic bytes OK)",
            }

    own_session = session is None
    sess = session or requests.Session()
    try:
        pdf_bytes, note, status_code = _fetch_pdf_candidate(sess, str(entry["url"]), timeout=timeout)
        resolved_url = str(entry["url"])

        # Fallback: parse landing_url HTML ("Muat Turun" / PDF anchor) if direct link fails or returns HTML
        landing_url = entry.get("landing_url")
        if pdf_bytes is None and landing_url:
            try:
                l_resp = sess.get(str(landing_url), headers=DEFAULT_HEADERS, timeout=timeout, allow_redirects=True)
                if l_resp.status_code == 200 and l_resp.text:
                    for cand_url in extract_pdf_links_from_html(l_resp.text, str(l_resp.url or landing_url))[:5]:
                        cand_bytes, cand_note, cand_status = _fetch_pdf_candidate(sess, cand_url, timeout=timeout, retries=1)
                        if cand_bytes is not None:
                            pdf_bytes = cand_bytes
                            resolved_url = cand_url
                            note = f"Resolved via landing_url ({cand_note})"
                            status_code = cand_status
                            break
                        note = f"{note}; landing candidate {cand_url} -> {cand_note}"
            except Exception as exc:
                note = f"{note}; landing_url failed: {exc}"

        if pdf_bytes is not None:
            tmp_path = dest_path.with_suffix(".pdf.tmp")
            tmp_path.write_bytes(pdf_bytes)
            tmp_path.replace(dest_path)
            return {
                "id": doc_id,
                "title": entry["title"],
                "status": "DOWNLOADED",
                "file_path": str(dest_path),
                "size_bytes": len(pdf_bytes),
                "sha256": sha256_bytes(pdf_bytes),
                "url": entry["url"],
                "resolved_url": resolved_url,
                "http_status": status_code,
                "note": note,
            }

        return {
            "id": doc_id,
            "title": entry["title"],
            "status": "MANUAL_DROP_IN_REQUIRED",
            "file_path": str(dest_path),
            "size_bytes": 0,
            "sha256": None,
            "url": entry["url"],
            "resolved_url": None,
            "http_status": status_code,
            "note": note,
            "manual_instructions": f"Download via browser from {entry['url']} and save as {dest_path}",
        }
    finally:
        if own_session:
            sess.close()


def _extract_pages_from_pdf(pdf_path: Path) -> List[Tuple[int, str]]:
    """Extract (1-based page_number, text) pairs using PyMuPDF (`fitz`) or `pypdf`."""
    try:
        import fitz  # PyMuPDF

        pages: List[Tuple[int, str]] = []
        with fitz.open(str(pdf_path)) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    pages.append((idx, txt))
        return pages
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages_out: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_out.append((idx, txt))
    return pages_out


def extract_local_cpg_chunks(
    manifest: Dict[str, Any],
    pdf_dir: Path,
    output_json: Path,
    max_chars: int = 1200,
    max_pages_per_doc: int = 160,
) -> Dict[str, Any]:
    """Extract page-grounded CPG chunks from verified PDFs for local fallback retrieval."""
    chunks: List[Dict[str, Any]] = []
    docs_processed = 0
    for entry in manifest.get("documents", []):
        doc_id = str(entry["id"])
        pdf_path = pdf_dir / str(entry.get("filename") or f"{doc_id}.pdf")
        if not pdf_path.is_file():
            continue
        raw = pdf_path.read_bytes()
        if not is_valid_pdf_bytes(raw):
            continue
        try:
            pages = _extract_pages_from_pdf(pdf_path)
        except Exception as exc:
            print(f"[WARN] Could not extract text from {pdf_path.name}: {exc}")
            continue

        docs_processed += 1
        for page_num, page_text in pages[:max_pages_per_doc]:
            clean_txt = " ".join(page_text.split())
            if len(clean_txt) < 40:
                continue
            start = 0
            part = 0
            while start < len(clean_txt):
                snippet = clean_txt[start : start + max_chars].strip()
                if len(snippet) >= 40:
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}_p{page_num}_{part}",
                            "doc_id": doc_id,
                            "title": entry["title"],
                            "issuer": entry.get("issuer", ""),
                            "page": int(page_num),
                            "clinical_domains": entry.get("clinical_domains", []),
                            "spectra_findings": entry.get("spectra_findings", []),
                            "text": snippet,
                        }
                    )
                start += max(200, max_chars - 150)
                part += 1

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "docs_processed": docs_processed,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_corpus_fetch(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    report_out: Path = DEFAULT_REPORT_PATH,
    chunks_out: Optional[Path] = None,
    timeout: int = 30,
    force: bool = False,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []
    with requests.Session() as sess:
        for entry in manifest.get("documents", []):
            res = download_corpus_item(entry, pdf_dir=pdf_dir, session=sess, timeout=timeout, force=force)
            results.append(res)

    ok_statuses = {"DOWNLOADED", "EXISTING_VERIFIED"}
    n_ok = sum(1 for r in results if r["status"] in ok_statuses)
    n_manual = len(results) - n_ok
    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "pdf_dir": str(pdf_dir),
        "total_documents": len(results),
        "verified_count": n_ok,
        "manual_drop_in_count": n_manual,
        "results": results,
    }
    if chunks_out is not None:
        chunk_res = extract_local_cpg_chunks(manifest=manifest, pdf_dir=pdf_dir, output_json=chunks_out)
        report["chunks_extracted"] = chunk_res["chunk_count"]
        report["chunks_docs_processed"] = chunk_res["docs_processed"]
        report["chunks_path"] = str(chunks_out)

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Download and verify SPECTRA-LHI official 14-PDF CPG corpus")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--chunks-out", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--extract-chunks", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout", type=int, default=35)
    args = parser.parse_args()

    rep = run_corpus_fetch(
        manifest_path=args.manifest,
        pdf_dir=args.pdf_dir,
        report_out=args.report_out,
        chunks_out=args.chunks_out if args.extract_chunks else None,
        timeout=args.timeout,
        force=args.force,
    )
    print(
        f"\nSPECTRA CPG Corpus Status: {rep['verified_count']}/{rep['total_documents']} verified PDFs "
        f"({rep['manual_drop_in_count']} manual drop-in required)"
    )
    for row in rep["results"]:
        kb = f"{row['size_bytes'] / 1024.0:.1f} KB" if row["size_bytes"] else "-"
        sha = (row["sha256"][:16] + "...") if row["sha256"] else "-"
        print(f"  - {row['id']:<30} {row['status']:<25} {kb:<12} {sha}")
    if rep.get("chunks_extracted") is not None:
        print(f"Extracted {rep['chunks_extracted']} local fallback chunks from {rep['chunks_docs_processed']} PDFs -> {rep['chunks_path']}")


if __name__ == "__main__":
    _cli()
