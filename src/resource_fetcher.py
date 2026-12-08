"""External open-data and code fetcher for PDF-only papers (Rule 5(a)(ii) & Rule 5(b))."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request

from src.ingestor import DATA_CODE_EXTENSIONS, _extract_text_section

FETCH_TIMEOUT_SECONDS = 10
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024  # 15 MB strict cap
_CHUNK_SIZE = 64 * 1024

ALLOWED_REPO_DOMAINS = {
    "github.com",
    "raw.githubusercontent.com",
    "zenodo.org",
    "figshare.com",
    "ndownloader.figshare.com",
    "osf.io",
    "datadryad.org",
}

DIRECT_DOWNLOAD_EXTENSIONS = {".csv", ".tsv", ".py", ".r"}
INGESTIBLE_DOWNLOAD_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".py",
    ".r",
    ".json",
    ".txt",
    ".sh",
}

# Rule 5(b): Strictly block search engines and third-party review/commentary platforms
BLOCKED_DOMAINS = {
    "google.com",
    "scholar.google.com",
    "bing.com",
    "duckduckgo.com",
    "yahoo.com",
    "semanticscholar.org",
    "perplexity.ai",
    "pubpeer.com",
    "retractionwatch.com",
    "openreview.net",
    "reddit.com",
    "twitter.com",
    "x.com",
    "medium.com",
    "wikipedia.org",
    "news.ycombinator.com",
}

_URL_REGEX = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}>\"'"

# Accession extractors: GEO (GSE...), SRA (SRP.../SRR...), dbGaP (phs...), Synapse (syn...)
_DBGAP_REGEX = re.compile(
    r"(?:dbGaP\s*[:=]?\s*)?\b(phs\d{5,}(?:\.v\d+)?(?:\.p\d+)?)\b",
    re.IGNORECASE,
)
_SYNAPSE_REGEX = re.compile(
    r"(?:Synapse\s*[:=]\s*(syn\d{4,})\b|\b(syn\d{6,})\b)",
    re.IGNORECASE,
)
_GEO_REGEX = re.compile(
    r"(?:GEO\s*[:=]?\s*)?\b(GSE\d{3,})\b",
    re.IGNORECASE,
)
_SRA_REGEX = re.compile(
    r"(?:SRA\s*[:=]?\s*)?\b((?:SRP|SRR)\d{3,})\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedResources:
    """Structured URLs and repository accession IDs cited inside a manuscript."""

    urls: list[str] = field(default_factory=list)
    dbgap_ids: list[str] = field(default_factory=list)
    synapse_ids: list[str] = field(default_factory=list)
    geo_ids: list[str] = field(default_factory=list)
    sra_ids: list[str] = field(default_factory=list)


@dataclass
class ExternalFetchResult:
    """Outcome of resolving external resources for a PDF-only paper."""

    skipped_due_to_local_data: bool = False
    downloaded_files: list[str] = field(default_factory=list)
    added_evidence_sections: list[str] = field(default_factory=list)
    not_run_entries: list[str] = field(default_factory=list)
    missing_info_entries: list[str] = field(default_factory=list)
    documented_problem_entries: list[str] = field(default_factory=list)
    data_dir: Path | None = None


def has_local_data_or_code(manifest: dict, data_dir: Path | None = None) -> bool:
    """Return True if the paper folder already contains local data or code files."""
    if data_dir is not None and Path(data_dir).is_dir():
        for p in Path(data_dir).rglob("*"):
            if p.is_file() and p.suffix.lower() != ".pdf":
                return True
    for rel_path in manifest.get("files", {}):
        ext = Path(rel_path).suffix.lower()
        if ext == ".pdf":
            continue
        if rel_path.startswith(("data/", "code/")) or ext in DATA_CODE_EXTENSIONS:
            return True
    return False


def _normalize_host(netloc: str) -> str:
    host = netloc.split("@")[-1].split(":")[0].lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _host_matches(host: str, domain_set: set[str]) -> bool:
    return any(host == d or host.endswith(f".{d}") for d in domain_set)


def _is_allowed_cited_url(url: str) -> bool:
    """Validate URL against Rule 5(a)(ii) allowlist and Rule 5(b) anti-search/review guard."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return False

    host = _normalize_host(parsed.netloc)
    if not host or host.startswith("search.") or _host_matches(host, BLOCKED_DOMAINS):
        return False

    path_lower = urllib.parse.unquote(parsed.path or "").lower()
    if "/search" in path_lower:
        return False

    if _host_matches(host, ALLOWED_REPO_DOMAINS):
        return True

    ext = Path(path_lower).suffix.lower()
    return ext in DIRECT_DOWNLOAD_EXTENSIONS


def normalize_download_url(url: str) -> str:
    """Convert GitHub blob links to raw file URLs so open code/data files download directly."""
    parsed = urllib.parse.urlparse(url)
    host = _normalize_host(parsed.netloc)
    if host == "github.com":
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 5 and parts[2] == "blob":
            owner, repo, _, ref = parts[:4]
            rel_file = "/".join(parts[4:])
            return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{rel_file}"
    return url


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def extract_cited_resources(manuscript_text: str) -> ExtractedResources:
    """Extract allowed open-science URLs and repository accession IDs from manuscript text."""
    raw_urls = [
        m.group(0).rstrip(_TRAILING_PUNCT) for m in _URL_REGEX.finditer(manuscript_text)
    ]
    allowed_urls = _dedupe_preserve_order(
        [u for u in raw_urls if _is_allowed_cited_url(u)]
    )

    dbgap_ids = _dedupe_preserve_order(
        [m.group(1).lower() for m in _DBGAP_REGEX.finditer(manuscript_text)]
    )
    synapse_raw = [
        (m.group(1) or m.group(2)).lower()
        for m in _SYNAPSE_REGEX.finditer(manuscript_text)
    ]
    synapse_ids = _dedupe_preserve_order(synapse_raw)

    geo_ids = _dedupe_preserve_order(
        [m.group(1).upper() for m in _GEO_REGEX.finditer(manuscript_text)]
    )
    sra_ids = _dedupe_preserve_order(
        [m.group(1).upper() for m in _SRA_REGEX.finditer(manuscript_text)]
    )

    return ExtractedResources(
        urls=allowed_urls,
        dbgap_ids=dbgap_ids,
        synapse_ids=synapse_ids,
        geo_ids=geo_ids,
        sra_ids=sra_ids,
    )


def _derive_safe_filename(url: str, content_type: str, used_names: set[str]) -> str | None:
    parsed = urllib.parse.urlparse(url)
    raw_name = Path(urllib.parse.unquote(parsed.path)).name
    clean_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name).strip("._")
    ext = Path(clean_name).suffix.lower()

    ct_lower = (content_type or "").lower()
    if ext not in INGESTIBLE_DOWNLOAD_EXTENSIONS:
        if "csv" in ct_lower:
            ext = ".csv"
        elif "tab-separated" in ct_lower or "tsv" in ct_lower:
            ext = ".tsv"
        elif "json" in ct_lower:
            ext = ".json"
        elif "python" in ct_lower:
            ext = ".py"
        else:
            return None
        stem = clean_name or "downloaded_resource"
        clean_name = f"{stem}{ext}"

    candidate = clean_name
    counter = 2
    while candidate in used_names:
        stem = Path(clean_name).stem
        suffix = Path(clean_name).suffix
        candidate = f"{stem}_{counter}{suffix}"
        counter += 1
    used_names.add(candidate)
    return candidate


def _download_open_file(url: str) -> tuple[bytes, str]:
    """Download an open data/code URL with strict timeout=10 and 15 MB cap."""
    fetch_url = normalize_download_url(url)
    req = urllib.request.Request(
        fetch_url,
        headers={"User-Agent": "ScientificPaperAuditSystem/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_SECONDS) as resp:
        status = getattr(resp, "status", 200) or 200
        if status < 200 or status >= 300:
            raise RuntimeError(f"HTTP status {status}")

        headers = getattr(resp, "headers", {}) or {}
        content_type = ""
        content_length = None
        if hasattr(headers, "get"):
            content_type = str(headers.get("Content-Type", "") or "")
            raw_len = headers.get("Content-Length")
            if raw_len is not None:
                try:
                    content_length = int(raw_len)
                except ValueError:
                    content_length = None

        if content_length is not None and content_length > MAX_DOWNLOAD_BYTES:
            raise ValueError(
                f"File size ({content_length} bytes) exceeds 15 MB safety limit"
            )

        if "text/html" in content_type.lower():
            raise ValueError(
                "Endpoint returned HTML web page instead of a raw open data/code file"
            )

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise ValueError("Streamed payload exceeds 15 MB safety limit")
            chunks.append(chunk)

        payload = b"".join(chunks)
        # Secondary HTML sniff in case Content-Type header was omitted
        head_sample = payload[:256].lstrip().lower()
        if head_sample.startswith((b"<!doctype html", b"<html")):
            raise ValueError(
                "Payload is an HTML landing page rather than a direct raw data/code file"
            )
        return payload, content_type


def resolve_external_resources(
    ingested: dict,
    staging_data_dir: Path,
) -> ExternalFetchResult:
    """Fetch open external data/code ONLY when local data/code is absent; log restricted/failed resources."""
    manifest = ingested["manifest"]
    existing_data_dir = ingested.get("data_dir")
    if has_local_data_or_code(manifest, existing_data_dir):
        return ExternalFetchResult(
            skipped_due_to_local_data=True,
            data_dir=existing_data_dir,
        )

    extracted = extract_cited_resources(ingested.get("formatted_evidence", ""))
    result = ExternalFetchResult(skipped_due_to_local_data=False)

    # 1. Restricted credential-gated accessions (dbGaP, Synapse) -> structured not_run + reporting_gaps
    for phs_id in extracted.dbgap_ids:
        result.not_run_entries.append(
            f"Controlled-access dataset dbGaP ({phs_id}): requires authorized credentials/IRB approval; not executed."
        )
        result.missing_info_entries.append(
            f"Individual-level data under dbGaP accession {phs_id} requires controlled-access credentials and is unavailable for open automated reproduction."
        )

    for syn_id in extracted.synapse_ids:
        result.not_run_entries.append(
            f"Controlled-access repository Synapse ({syn_id}): requires authenticated Synapse credentials; not executed."
        )
        result.missing_info_entries.append(
            f"Dataset/code under Synapse accession {syn_id} requires authenticated credentials and cannot be openly fetched."
        )

    # 2. Public archive accessions without direct <15 MB open file download
    for gse_id in extracted.geo_ids:
        result.not_run_entries.append(
            f"Public archive accession GEO ({gse_id}) cited without direct <=15 MB tabular/script file URL; raw series not executed automatically."
        )

    for sra_id in extracted.sra_ids:
        result.not_run_entries.append(
            f"Raw sequencing archive SRA ({sra_id}) cited; large raw sequencing reads are outside <=15 MB sandbox scope."
        )

    # 3. Attempt direct download of cited open data/code URLs (timeout=10s, <=15 MB)
    used_names: set[str] = set()
    for url in extracted.urls:
        if not _is_allowed_cited_url(url):
            continue
        try:
            payload, content_type = _download_open_file(url)
            filename = _derive_safe_filename(url, content_type, used_names)
            if filename is None:
                result.not_run_entries.append(
                    f"External URL {url} did not resolve to a supported open data/code file (.csv, .tsv, .py, .R); skipped."
                )
                result.missing_info_entries.append(
                    f"Cited repository URL {url} does not expose a direct raw open data or script file."
                )
                continue

            staging_data_dir.mkdir(parents=True, exist_ok=True)
            dest_path = staging_data_dir / filename
            dest_path.write_bytes(payload)

            rel_key = f"data/{filename}"
            numbered_section = _extract_text_section(dest_path, rel_key, manifest)
            result.downloaded_files.append(rel_key)
            result.added_evidence_sections.append(numbered_section)
        except Exception as exc:
            reason = str(exc).strip() or type(exc).__name__
            result.not_run_entries.append(
                f"External resource download failed for {url}: {reason}"
            )
            result.missing_info_entries.append(
                f"Cited external data/code resource ({url}) could not be retrieved automatically ({reason})."
            )

    if result.downloaded_files:
        result.data_dir = staging_data_dir

    return result


def append_sections_to_untrusted_evidence(
    formatted_evidence: str, extra_sections: list[str]
) -> str:
    """Insert newly fetched L001:-anchored file sections inside the existing <untrusted_paper_evidence> wrapper."""
    if not extra_sections:
        return formatted_evidence
    closing_tag = "</untrusted_paper_evidence>"
    addition = "\n\n".join(extra_sections)
    if formatted_evidence.rstrip().endswith(closing_tag):
        idx = formatted_evidence.rfind(closing_tag)
        prefix = formatted_evidence[:idx].rstrip("\n")
        return f"{prefix}\n\n{addition}\n{closing_tag}"
    return f"{formatted_evidence}\n\n{addition}"
