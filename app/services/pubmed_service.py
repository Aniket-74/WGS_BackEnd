"""
==============================================================================
  PubMed Service — NCBI E-utilities Integration
==============================================================================
  Fetches top research articles from PubMed related to a cancer gene.
  Uses NCBI E-utilities (no API key required for ≤3 req/s; key optional).

  Pipeline:
    1. esearch  → query gene name → get list of PMIDs
    2. efetch   → fetch article XML by PMID list
    3. parse    → extract PMID, title, abstract, authors, journal, year
    4. cache    → in-memory LRU cache (TTL: 6 hours) to avoid rate limits

  NCBI Rate Limits:
    - Without API key : ≤ 3 requests / second
    - With API key    : ≤ 10 requests / second
    Set NCBI_API_KEY in .env to increase throughput.
==============================================================================
"""

import os
import time
import logging
import asyncio
import hashlib
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from functools import lru_cache

import httpx

logger = logging.getLogger(__name__)

# ── NCBI E-utilities base URLs ────────────────────────────────────────────────
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# ── Config ────────────────────────────────────────────────────────────────────
NCBI_API_KEY   = os.getenv("NCBI_API_KEY", "")          # Optional — set in .env
DEFAULT_TOP_N  = 5                                        # Articles to return
CACHE_TTL_SECS = 6 * 3600                                 # 6 hours
MIN_REQ_GAP    = 0.34                                     # ~3 req/s without key


# ══════════════════════════════════════════════════════════════════════════════
#  IN-MEMORY CACHE
# ══════════════════════════════════════════════════════════════════════════════

class TTLCache:
    """Simple thread-safe in-memory cache with per-entry TTL."""

    def __init__(self, ttl_seconds: int = CACHE_TTL_SECS, max_size: int = 200):
        self._store: Dict[str, Dict[str, Any]] = {}
        self._ttl   = ttl_seconds
        self._max   = max_size

    def _key(self, gene: str, top_n: int) -> str:
        return hashlib.md5(f"{gene.lower()}:{top_n}".encode()).hexdigest()

    def get(self, gene: str, top_n: int) -> Optional[List[Dict]]:
        key   = self._key(gene, top_n)
        entry = self._store.get(key)
        if not entry:
            return None
        if datetime.utcnow() > entry["expires"]:
            del self._store[key]
            return None
        logger.debug(f"PubMed cache HIT for '{gene}'")
        return entry["data"]

    def set(self, gene: str, top_n: int, data: List[Dict]) -> None:
        if len(self._store) >= self._max:
            # Evict oldest entry
            oldest = min(self._store, key=lambda k: self._store[k]["expires"])
            del self._store[oldest]
        self._store[self._key(gene, top_n)] = {
            "data":    data,
            "expires": datetime.utcnow() + timedelta(seconds=self._ttl),
        }
        logger.debug(f"PubMed cache SET for '{gene}' ({len(data)} articles)")


# ══════════════════════════════════════════════════════════════════════════════
#  XML PARSING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _safe_text(element: Optional[ET.Element], default: str = "") -> str:
    """Return stripped text from an XML element, or default if None."""
    if element is None:
        return default
    return (element.text or "").strip() or default


def _extract_abstract(article_node: ET.Element) -> str:
    """
    Concatenate all AbstractText sections.
    Handles structured abstracts (Background, Methods, Results, Conclusion).
    """
    parts = []
    for ab_text in article_node.findall(".//AbstractText"):
        label = ab_text.get("Label")
        text  = (ab_text.text or "").strip()
        if text:
            parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts) if parts else "Abstract not available."


def _extract_authors(article_node: ET.Element) -> List[str]:
    """Extract up to 5 author last names."""
    authors = []
    for author in article_node.findall(".//Author")[:5]:
        last  = _safe_text(author.find("LastName"))
        fore  = _safe_text(author.find("ForeName"))
        name  = f"{last} {fore}".strip()
        if name:
            authors.append(name)
    return authors


def _parse_article(article_node: ET.Element) -> Optional[Dict[str, Any]]:
    """Parse a single <PubmedArticle> XML node into a structured dict."""
    try:
        pmid    = _safe_text(article_node.find(".//PMID"))
        title   = _safe_text(article_node.find(".//ArticleTitle"),
                              default="Title not available")
        # Strip HTML-like tags sometimes present in titles
        title   = title.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", "")

        abstract = _extract_abstract(article_node)
        authors  = _extract_authors(article_node)

        # Journal & publication year
        journal  = _safe_text(article_node.find(".//Journal/Title"),
                               default="Unknown Journal")
        pub_year = _safe_text(
            article_node.find(".//PubDate/Year")
            or article_node.find(".//PubDate/MedlineDate"),
            default="Unknown Year"
        )
        # Extract just the 4-digit year if MedlineDate includes extra info
        if len(pub_year) > 4:
            pub_year = pub_year[:4]

        if not pmid:
            return None

        return {
            "pmid":        pmid,
            "title":       title,
            "abstract":    abstract,
            "authors":     authors,
            "journal":     journal,
            "year":        pub_year,
            "pubmed_url":  f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }
    except Exception as e:
        logger.warning(f"Failed to parse article node: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  PUBMED SERVICE
# ══════════════════════════════════════════════════════════════════════════════

class PubMedService:
    """
    Async service for querying PubMed via NCBI E-utilities.
    Uses an internal TTL cache and respects NCBI rate limits.
    """

    def __init__(self):
        self._cache       = TTLCache()
        self._last_req_ts = 0.0
        self._base_params = {"tool": "GeneMutateAI", "email": "genetool@project.ai"}
        if NCBI_API_KEY:
            self._base_params["api_key"] = NCBI_API_KEY
            logger.info("PubMedService: NCBI API key loaded (10 req/s limit).")
        else:
            logger.info("PubMedService: No NCBI API key — operating at 3 req/s.")

    async def _throttle(self) -> None:
        """Enforce minimum gap between NCBI HTTP requests."""
        now     = time.monotonic()
        elapsed = now - self._last_req_ts
        gap     = MIN_REQ_GAP if not NCBI_API_KEY else 0.10
        if elapsed < gap:
            await asyncio.sleep(gap - elapsed)
        self._last_req_ts = time.monotonic()

    async def _esearch(self, client: httpx.AsyncClient, gene: str, top_n: int) -> List[str]:
        """Search PubMed and return a list of PMIDs."""
        await self._throttle()
        query  = f"{gene}[Gene Name] AND cancer[MeSH Terms] AND mutation[MeSH Terms]"
        params = {
            **self._base_params,
            "db":       "pubmed",
            "term":     query,
            "retmax":   top_n,
            "retmode":  "json",
            "sort":     "relevance",
        }
        resp = await client.get(ESEARCH_URL, params=params, timeout=15.0)
        resp.raise_for_status()
        data  = resp.json()
        pmids = data.get("esearchresult", {}).get("idlist", [])
        logger.info(f"PubMed esearch '{gene}': {len(pmids)} PMIDs found.")
        return pmids

    async def _efetch(self, client: httpx.AsyncClient, pmids: List[str]) -> List[Dict[str, Any]]:
        """Fetch full article XML for a list of PMIDs and parse them."""
        if not pmids:
            return []
        await self._throttle()
        params = {
            **self._base_params,
            "db":      "pubmed",
            "id":      ",".join(pmids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        resp = await client.get(EFETCH_URL, params=params, timeout=20.0)
        resp.raise_for_status()

        root     = ET.fromstring(resp.text)
        articles = []
        for node in root.findall(".//PubmedArticle"):
            parsed = _parse_article(node)
            if parsed:
                articles.append(parsed)
        return articles

    async def fetch_articles(
        self,
        gene:  str,
        top_n: int = DEFAULT_TOP_N,
    ) -> Dict[str, Any]:
        """
        Main public method.

        Returns:
            {
              "gene": str,
              "total_found": int,
              "articles": [ { pmid, title, abstract, authors, journal, year, url } ]
              "cached": bool,
              "fetched_at": ISO timestamp
            }
        """
        gene  = gene.strip().upper()
        top_n = max(1, min(top_n, 20))        # clamp 1–20

        # ── Cache check ────────────────────────────────────────────────────
        cached = self._cache.get(gene, top_n)
        if cached is not None:
            return {
                "gene":        gene,
                "total_found": len(cached),
                "articles":    cached,
                "cached":      True,
                "fetched_at":  datetime.utcnow().isoformat(),
            }

        # ── Live fetch ─────────────────────────────────────────────────────
        async with httpx.AsyncClient(follow_redirects=True) as client:
            try:
                pmids    = await self._esearch(client, gene, top_n)
                articles = await self._efetch(client, pmids)
            except httpx.TimeoutException:
                logger.error(f"PubMed timeout for gene '{gene}'")
                raise TimeoutError("PubMed API timed out. Please retry in a moment.")
            except httpx.HTTPStatusError as e:
                logger.error(f"PubMed HTTP error: {e.response.status_code}")
                raise RuntimeError(f"PubMed returned HTTP {e.response.status_code}.")

        self._cache.set(gene, top_n, articles)

        return {
            "gene":        gene,
            "total_found": len(articles),
            "articles":    articles,
            "cached":      False,
            "fetched_at":  datetime.utcnow().isoformat(),
        }


# Singleton instance
pubmed_service = PubMedService()
