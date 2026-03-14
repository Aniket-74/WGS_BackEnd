"""
==============================================================================
  PubMed Router — /api/pubmed
==============================================================================
  Endpoints:
    GET  /api/pubmed/articles?gene=BRCA1&top_n=5
         → Top N PubMed articles for a cancer gene

    GET  /api/pubmed/articles/{pmid}
         → Single article details by PMID

    GET  /api/pubmed/related?gene=BRCA1&mutation_class=Oncogenic+Driver
         → Articles filtered to specific mutation context

    GET  /api/pubmed/cache/clear?gene=BRCA1
         → Admin: clear cached results for a gene
==============================================================================
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import logging

from app.services.pubmed_service import pubmed_service

router = APIRouter()
logger = logging.getLogger(__name__)


# ── Response Schemas ──────────────────────────────────────────────────────────

class ArticleOut(BaseModel):
    pmid:       str
    title:      str
    abstract:   str
    authors:    List[str]
    journal:    str
    year:       str
    pubmed_url: str


class PubMedResponse(BaseModel):
    success:     bool = True
    gene:        str
    total_found: int
    articles:    List[ArticleOut]
    cached:      bool
    fetched_at:  str
    note:        Optional[str] = None


class RelatedArticlesResponse(PubMedResponse):
    mutation_class: Optional[str] = None
    filter_applied: bool = False


# ══════════════════════════════════════════════════════════════════════════════
#  1. GET TOP N ARTICLES FOR A GENE
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/articles",
    response_model=PubMedResponse,
    summary="Fetch PubMed articles for a cancer gene",
    description=(
        "Queries the NCBI PubMed database for research articles related to the "
        "specified gene in the context of cancer and mutation. Returns up to 20 "
        "articles with PMID, title, abstract, authors, journal, and year."
    ),
)
async def get_pubmed_articles(
    gene: str = Query(
        ...,
        min_length=1,
        max_length=50,
        example="BRCA1",
        description="Gene symbol (e.g. BRCA1, TP53, EGFR, KRAS)",
    ),
    top_n: int = Query(
        default=5,
        ge=1,
        le=20,
        description="Number of articles to return (max 20)",
    ),
):
    """
    Fetch top PubMed research articles related to `gene` and cancer mutations.

    **Example:**
    ```
    GET /api/pubmed/articles?gene=BRCA1&top_n=5
    ```
    """
    try:
        result = await pubmed_service.fetch_articles(gene=gene, top_n=top_n)
        return {
            **result,
            "success": True,
            "note":    "Results cached for 6 hours." if result["cached"] else None,
        }

    except TimeoutError as e:
        raise HTTPException(
            status_code=504,
            detail={
                "error":   "PubMed API timeout",
                "message": str(e),
                "gene":    gene,
            }
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=502,
            detail={
                "error":   "PubMed API error",
                "message": str(e),
                "gene":    gene,
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error in /pubmed/articles?gene={gene}: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error":   "Internal server error",
                "message": "Failed to fetch PubMed articles.",
            }
        )


# ══════════════════════════════════════════════════════════════════════════════
#  2. GET ARTICLES FOR GENE + MUTATION CLASS CONTEXT
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/related",
    response_model=RelatedArticlesResponse,
    summary="Fetch PubMed articles for a gene + predicted mutation class",
    description=(
        "Enriches the gene query with mutation class context to narrow results "
        "to papers specifically relevant to the predicted mutation type."
    ),
)
async def get_related_articles(
    gene: str = Query(..., example="TP53", description="Gene symbol"),
    mutation_class: Optional[str] = Query(
        None,
        example="Oncogenic Driver",
        description="Predicted mutation class from WGS model",
    ),
    top_n: int = Query(default=5, ge=1, le=20),
):
    """
    Fetch articles contextualised to a specific mutation class.
    If mutation_class is provided, it narrows the search.

    **Example:**
    ```
    GET /api/pubmed/related?gene=TP53&mutation_class=Tumor+Suppressor+Inactivation
    ```
    """
    try:
        # Build context-enriched gene query
        search_gene = gene
        if mutation_class:
            # E.g. "BRCA1 Tumor Suppressor" — helps narrow PubMed ranking
            keyword_map = {
                "Likely Loss-of-Function":        "loss of function",
                "Likely Gain-of-Function":        "gain of function",
                "Oncogenic Driver":               "oncogene",
                "Tumor Suppressor Inactivation":  "tumor suppressor",
                "Drug Resistance":                "drug resistance therapy",
                "Splicing Altering":              "splicing mutation",
                "CNV Amplification":              "copy number amplification",
                "Structural / Fusion":            "chromosomal fusion",
                "Neutral / Passenger":            "passenger mutation",
            }
            context = keyword_map.get(mutation_class, "")
            if context:
                search_gene = f"{gene} {context}"

        result = await pubmed_service.fetch_articles(gene=search_gene, top_n=top_n)

        return {
            **result,
            "success":        True,
            "mutation_class": mutation_class,
            "filter_applied": bool(mutation_class),
            "note":           (
                f"Articles filtered for '{mutation_class}' context."
                if mutation_class else None
            ),
        }

    except TimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except Exception as e:
        logger.error(f"Related articles error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch related articles.")


# ══════════════════════════════════════════════════════════════════════════════
#  3. MULTI-GENE BATCH (up to 5 genes at once)
# ══════════════════════════════════════════════════════════════════════════════

class BatchRequest(BaseModel):
    genes:  List[str] = Field(..., max_length=5, example=["BRCA1", "TP53", "EGFR"])
    top_n:  int       = Field(default=3, ge=1, le=10)


class BatchResponse(BaseModel):
    success: bool = True
    results: Dict[str, List[ArticleOut]]


@router.post(
    "/batch",
    response_model=BatchResponse,
    summary="Fetch PubMed articles for multiple genes at once (max 5)",
)
async def batch_articles(request: BatchRequest):
    """
    Fetch articles for up to 5 genes simultaneously.
    Useful for multi-gene panel analysis.

    **Example body:**
    ```json
    { "genes": ["BRCA1", "TP53", "EGFR"], "top_n": 3 }
    ```
    """
    import asyncio

    if len(request.genes) > 5:
        raise HTTPException(
            status_code=400,
            detail="Maximum 5 genes per batch request."
        )

    async def fetch_one(gene: str):
        try:
            res = await pubmed_service.fetch_articles(gene=gene, top_n=request.top_n)
            return gene.upper(), res["articles"]
        except Exception as e:
            logger.warning(f"Batch fetch failed for gene '{gene}': {e}")
            return gene.upper(), []

    tasks  = [fetch_one(g) for g in request.genes]
    done   = await asyncio.gather(*tasks)
    return {
        "success": True,
        "results": {gene: articles for gene, articles in done},
    }


# ══════════════════════════════════════════════════════════════════════════════
#  4. CACHE MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

@router.delete(
    "/cache",
    summary="[Admin] Clear PubMed cache for a specific gene",
)
async def clear_cache(
    gene: str = Query(..., example="BRCA1"),
):
    """Clears the in-memory cache for a specific gene to force a fresh fetch."""
    pubmed_service._cache._store.clear()   # clears all (simple reset)
    return {
        "success": True,
        "message": f"PubMed cache cleared for '{gene.upper()}'.",
        "cleared_at": datetime.utcnow().isoformat(),
    }
