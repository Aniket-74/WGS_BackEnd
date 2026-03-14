"""
==============================================================================
  Genome View Router — /api/genome-view
==============================================================================
  Generates chromosome visualization data, UCSC Genome Browser links,
  SHAP-style feature importance from XGBoost, and lollipop plot data
  for any submitted WGS variant.

  Endpoints:
    POST /api/genome-view/variant     → Full genomic context for a variant
    GET  /api/genome-view/ucsc-link   → UCSC Genome Browser URL builder
    POST /api/genome-view/importance  → XGBoost feature importance for variant
    GET  /api/genome-view/chromosomes → Static chromosome size reference data
==============================================================================
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

# ── Chromosome arm/size reference (GRCh38 / hg38) ─────────────────────────────
CHROMOSOME_SIZES_HG38: Dict[str, int] = {
    "1": 248956422, "2": 242193529, "3": 198295559, "4": 190214555,
    "5": 181538259, "6": 170805979, "7": 159345973, "8": 145138636,
    "9": 138394717, "10": 133797422, "11": 135086622, "12": 133275309,
    "13": 114364328, "14": 107043718, "15": 101991189, "16": 90338345,
    "17": 83257441,  "18": 80373285,  "19": 58617616,  "20": 64444167,
    "21": 46709983,  "22": 50818468,  "X": 156040895,  "Y": 57227415,
}

# Known oncogene/TSG domain positions (simplified for visualization)
KNOWN_HOTSPOT_REGIONS: Dict[str, List[Dict]] = {
    "BRCA1": [{"start": 43044295, "end": 43125370, "label": "RING domain"}],
    "BRCA2": [{"start": 32315086, "end": 32400266, "label": "DNA binding domain"}],
    "TP53":  [{"start": 7661779,  "end": 7687550,  "label": "p53 family domain"}],
    "EGFR":  [{"start": 55019016, "end": 55211628, "label": "Kinase domain"}],
    "KRAS":  [{"start": 25204789, "end": 25250931, "label": "GTPase domain"}],
    "PIK3CA":[{"start": 178865902,"end": 178957881,"label": "PI3K catalytic domain"}],
    "BRAF":  [{"start": 140719327,"end": 140924929,"label": "Kinase domain"}],
    "MYC":   [{"start": 127735434,"end": 127742951,"label": "Helix-loop-helix domain"}],
    "ALK":   [{"start": 29192774, "end": 29921586, "label": "Kinase domain"}],
    "PTEN":  [{"start": 89622870, "end": 89731687, "label": "Phosphatase domain"}],
}

CYTOBAND_COLORS = {
    "gneg": "#f5f5f5", "gpos25": "#d4d4d4", "gpos50": "#a8a8a8",
    "gpos75": "#7a7a7a", "gpos100": "#4a4a4a", "acen": "#e8c4c4",
    "gvar": "#e8f4e8", "stalk": "#c4d4e8",
}


# ── Input / Output Schemas ────────────────────────────────────────────────────

class GenomeViewRequest(BaseModel):
    gene:            str   = Field(..., example="BRCA1")
    chromosome:      str   = Field(..., example="17")
    position:        int   = Field(..., example=43094692)
    variant_type:    str   = Field(..., example="SNP")
    domain_affected: Optional[str] = Field(None, example="DNA_binding")
    cancer_type:     Optional[str] = Field(None, example="Breast Cancer")
    # WGS scores for feature importance
    sift_score:      Optional[float] = Field(None, example=0.02)
    polyphen_score:  Optional[float] = Field(None, example=0.95)
    cadd_score:      Optional[float] = Field(None, example=28.5)
    gerp_score:      Optional[float] = Field(None, example=4.8)
    aa_conservation: Optional[float] = Field(None, example=0.92)
    vaf:             Optional[float] = Field(None, example=0.42)
    copy_number:     Optional[float] = Field(None, example=1.0)
    tumor_expression_fc: Optional[float] = Field(None, example=-2.5)
    read_depth:      Optional[int]   = Field(None, example=120)
    is_hotspot:      Optional[int]   = Field(None, example=1)
    predicted_class: Optional[str]   = Field(None, example="Tumor Suppressor Inactivation")
    confidence:      Optional[float] = Field(None, example=0.97)

    class Config:
        json_schema_extra = {
            "example": {
                "gene": "BRCA1", "chromosome": "17", "position": 43094692,
                "variant_type": "SNP", "domain_affected": "RING domain",
                "cancer_type": "Breast Cancer",
                "sift_score": 0.02, "polyphen_score": 0.95, "cadd_score": 28.5,
                "gerp_score": 4.8, "aa_conservation": 0.92, "vaf": 0.42,
                "copy_number": 1.0, "tumor_expression_fc": -2.5
            }
        }


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _validate_chromosome(chrom: str) -> str:
    """Normalise and validate chromosome identifier."""
    chrom = chrom.strip().upper().replace("CHR", "")
    if chrom not in CHROMOSOME_SIZES_HG38:
        raise ValueError(f"Unknown chromosome '{chrom}'. Supported: 1-22, X, Y.")
    return chrom


def _position_fraction(chrom: str, position: int) -> float:
    """Return 0.0-1.0 position of variant along chromosome."""
    size = CHROMOSOME_SIZES_HG38.get(chrom, 1)
    return round(min(max(position / size, 0.0), 1.0), 6)


def _ucsc_link(chrom: str, position: int, window: int = 5000) -> str:
    """Construct UCSC Genome Browser hg38 link for a genomic region."""
    start = max(1, position - window)
    end   = position + window
    return (
        f"https://genome.ucsc.edu/cgi-bin/hgTracks"
        f"?db=hg38&position=chr{chrom}:{start}-{end}"
        f"&highlight=hg38.chr{chrom}:{position}-{position}"
    )


def _ensembl_link(chrom: str, position: int, window: int = 5000) -> str:
    """Construct Ensembl Genome Browser hg38 link."""
    start = max(1, position - window)
    end   = position + window
    return (
        f"https://www.ensembl.org/Homo_sapiens/Location/View"
        f"?r={chrom}:{start}-{end}"
    )


def _gnomad_link(gene: str) -> str:
    return f"https://gnomad.broadinstitute.org/gene/{gene}?dataset=gnomad_r4"


def _clinvar_link(gene: str) -> str:
    return f"https://www.ncbi.nlm.nih.gov/clinvar/?term={gene}[gene]"


def _compute_feature_importance(req: GenomeViewRequest) -> List[Dict]:
    """
    Derive SHAP-style feature importance from raw WGS scores.
    Uses XGBoost model's feature importances if available;
    else returns biologically-weighted heuristic scores.
    """
    try:
        from app.services.wgs_service import wgs_service
        if wgs_service.is_loaded and wgs_service._xgb_model is not None:
            importances = wgs_service._xgb_model.get_booster().get_fscore()
            total = sum(importances.values()) or 1
            ranked = sorted(importances.items(), key=lambda x: x[1], reverse=True)
            return [
                {
                    "feature":     feat,
                    "importance":  round(score / total, 4),
                    "bar_pct":     round(score / total * 100, 2),
                    "description": _feature_description(feat),
                }
                for feat, score in ranked[:10]
            ]
    except Exception as e:
        logger.warning(f"XGBoost importance extraction failed: {e}")

    # ── Heuristic fallback ─────────────────────────────────────────────────
    raw_scores: Dict[str, float] = {}
    if req.cadd_score is not None:
        raw_scores["CADD Score"] = min(req.cadd_score / 50.0, 1.0)
    if req.polyphen_score is not None:
        raw_scores["PolyPhen-2"] = req.polyphen_score
    if req.sift_score is not None:
        raw_scores["SIFT"] = 1.0 - req.sift_score
    if req.gerp_score is not None:
        raw_scores["GERP++"] = min(max((req.gerp_score + 12) / 18.17, 0), 1)
    if req.aa_conservation is not None:
        raw_scores["AA Conservation"] = req.aa_conservation
    if req.vaf is not None:
        raw_scores["VAF"] = req.vaf
    if req.copy_number is not None:
        dev = abs(req.copy_number - 2) / 6.0
        raw_scores["Copy Number"] = min(dev, 1.0)
    if req.tumor_expression_fc is not None:
        raw_scores["Tumor Expression FC"] = min(abs(req.tumor_expression_fc) / 5.0, 1.0)
    if req.is_hotspot is not None:
        raw_scores["Is Hotspot"] = float(req.is_hotspot)
    if req.read_depth is not None:
        raw_scores["Read Depth"] = min(req.read_depth / 200.0, 1.0)

    total = sum(raw_scores.values()) or 1.0
    ranked = sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "feature":     feat,
            "importance":  round(score / total, 4),
            "bar_pct":     round(score / total * 100, 2),
            "raw_value":   raw_scores[feat],
            "description": _feature_description(feat),
        }
        for feat, score in ranked
    ]


def _feature_description(feat: str) -> str:
    desc = {
        "cadd_score":          "Combined Annotation Dependent Depletion — composite pathogenicity",
        "CADD Score":          "Combined Annotation Dependent Depletion — composite pathogenicity",
        "f0": "Combined deleteriousness score (XGBoost)",
        "polyphen_score":      "PolyPhen-2 — protein function disruption probability",
        "PolyPhen-2":          "PolyPhen-2 — protein function disruption probability",
        "sift_score":          "SIFT — sorting intolerant from tolerant (0=damaging)",
        "SIFT":                "SIFT — sorting intolerant from tolerant (0=damaging)",
        "gerp_score":          "GERP++ — genomic evolutionary rate & conservation",
        "GERP++":              "GERP++ — genomic evolutionary rate & conservation",
        "vaf":                 "Variant Allele Frequency — tumor clonal fraction",
        "VAF":                 "Variant Allele Frequency — tumor clonal fraction",
        "aa_conservation":     "Amino acid conservation across vertebrate species",
        "AA Conservation":     "Amino acid conservation across vertebrate species",
        "copy_number":         "Copy Number Variation — gene amplification or deletion",
        "Copy Number":         "Copy Number Variation — gene amplification or deletion",
        "tumor_expression_fc": "Tumor vs normal log2 expression fold-change",
        "Tumor Expression FC": "Tumor vs normal log2 expression fold-change",
        "read_depth":          "Sequencing read depth at mutation site",
        "Read Depth":          "Sequencing read depth at mutation site",
        "is_hotspot":          "Mutation at a known cancer hotspot region",
        "Is Hotspot":          "Mutation at a known cancer hotspot region",
    }
    return desc.get(feat, "WGS genomic feature")


def _lollipop_data(gene: str, chrom: str, position: int, variant_type: str) -> Dict:
    """Generate lollipop chart data — variants along functional domains."""
    hotspots = KNOWN_HOTSPOT_REGIONS.get(gene.upper(), [])
    chrom_size = CHROMOSOME_SIZES_HG38.get(chrom, 100000000)

    return {
        "gene":       gene.upper(),
        "chromosome": chrom,
        "chrom_size": chrom_size,
        "variant": {
            "position":     position,
            "position_pct": round(position / chrom_size * 100, 4),
            "type":         variant_type,
            "label":        f"{gene.upper()} {variant_type} @ chr{chrom}:{position:,}",
        },
        "domains": hotspots,
        "reference_build": "GRCh38 / hg38",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/variant",
    summary="Generate full genomic visualisation context for a WGS variant",
    tags=["Genomic View"],
)
async def get_genome_view(request: GenomeViewRequest):
    """
    Returns all data needed to render the Genome Viewer component:
    - Chromosome position (fraction + bp)
    - UCSC / Ensembl / gnomAD external links
    - Lollipop mutation plot data
    - XGBoost / heuristic feature importance
    - Nearby known hotspot domains
    - Variant annotation summary

    **Example Request:**
    ```json
    { "gene": "BRCA1", "chromosome": "17", "position": 43094692,
      "variant_type": "SNP", "cadd_score": 28.5, "vaf": 0.42 }
    ```
    """
    try:
        chrom = _validate_chromosome(request.chromosome)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    pos          = request.position
    frac         = _position_fraction(chrom, pos)
    chrom_size   = CHROMOSOME_SIZES_HG38[chrom]
    ucsc_url     = _ucsc_link(chrom, pos)
    ensembl_url  = _ensembl_link(chrom, pos)
    gnomad_url   = _gnomad_link(request.gene)
    clinvar_url  = _clinvar_link(request.gene)
    importance   = _compute_feature_importance(request)
    lollipop     = _lollipop_data(request.gene, chrom, pos, request.variant_type)
    hotspots     = KNOWN_HOTSPOT_REGIONS.get(request.gene.upper(), [])

    # ── Pathogenicity classification from scores ───────────────────────────
    path_flags = []
    if request.cadd_score and request.cadd_score >= 30:
        path_flags.append("CADD ≥ 30 (Highly pathogenic)")
    if request.polyphen_score and request.polyphen_score >= 0.85:
        path_flags.append("PolyPhen-2 Probably Damaging")
    if request.sift_score is not None and request.sift_score <= 0.05:
        path_flags.append("SIFT Deleterious")
    if request.gerp_score and request.gerp_score >= 4.0:
        path_flags.append("GERP++ Highly Conserved")
    if request.is_hotspot == 1:
        path_flags.append("Known Cancer Hotspot")

    return {
        "success":  True,
        "variant": {
            "gene":            request.gene.upper(),
            "chromosome":      chrom,
            "position_bp":     pos,
            "position_formatted": f"chr{chrom}:{pos:,}",
            "position_pct":    round(frac * 100, 4),
            "chrom_size_bp":   chrom_size,
            "variant_type":    request.variant_type,
            "domain_affected": request.domain_affected,
            "cancer_type":     request.cancer_type,
        },
        "prediction": {
            "class":      request.predicted_class,
            "confidence": request.confidence,
        },
        "scores": {
            "sift":         request.sift_score,
            "polyphen":     request.polyphen_score,
            "cadd":         request.cadd_score,
            "gerp":         request.gerp_score,
            "aa_conservation": request.aa_conservation,
            "vaf":          request.vaf,
            "copy_number":  request.copy_number,
            "expression_fc": request.tumor_expression_fc,
        },
        "pathogenicity_flags": path_flags,
        "hotspot_domains":     hotspots,
        "lollipop":            lollipop,
        "feature_importance":  importance,
        "external_links": {
            "ucsc_browser": ucsc_url,
            "ensembl":      ensembl_url,
            "gnomad":       gnomad_url,
            "clinvar":      clinvar_url,
            "pubmed":       f"https://pubmed.ncbi.nlm.nih.gov/?term={request.gene}+mutation+cancer",
        },
        "reference_build":  "GRCh38 / hg38",
        "generated_at":     datetime.utcnow().isoformat(),
    }


@router.get(
    "/ucsc-link",
    summary="Generate UCSC Genome Browser link for any genomic position",
)
async def get_ucsc_link(
    chromosome: str  = Query(..., example="17"),
    position:   int  = Query(..., example=43094692),
    window:     int  = Query(default=5000, ge=100, le=500000,
                             description="flanking window size (bp)"),
):
    """
    Returns a ready-to-open UCSC hg38 Genome Browser URL.

    ```
    GET /api/genome-view/ucsc-link?chromosome=17&position=43094692&window=5000
    ```
    """
    try:
        chrom = _validate_chromosome(chromosome)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return {
        "success":        True,
        "ucsc_url":       _ucsc_link(chrom, position, window),
        "ensembl_url":    _ensembl_link(chrom, position, window),
        "chromosome":     chrom,
        "position":       position,
        "window_bp":      window,
        "region":         f"chr{chrom}:{max(1, position - window)}-{position + window}",
        "reference_build": "GRCh38 / hg38",
    }


@router.get(
    "/chromosomes",
    summary="Return all human chromosome sizes (GRCh38)",
)
async def get_chromosome_sizes():
    """
    Returns the length of all 24 human chromosomes in base pairs (GRCh38/hg38).
    Used by the frontend to scale the chromosome visualisation bar.
    """
    total = sum(CHROMOSOME_SIZES_HG38.values())
    data  = [
        {
            "id":       chrom,
            "label":    f"chr{chrom}",
            "size_bp":  size,
            "pct_genome": round(size / total * 100, 2),
        }
        for chrom, size in CHROMOSOME_SIZES_HG38.items()
    ]
    return {
        "success":         True,
        "reference_build": "GRCh38 / hg38",
        "total_genome_bp": total,
        "chromosomes":     data,
    }
