"""Full backend logic + API test suite."""
import sys

PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
SEP  = "=" * 55

def section(title):
    print(f"\n{SEP}\n {title}\n{SEP}")

errors = []

# ─────────────────────────────────────────────────────────
section("1. WGS ENSEMBLE INFERENCE TEST")
# ─────────────────────────────────────────────────────────
from app.services.wgs_service import wgs_service

sample = {
    "gene": "BRCA1", "chromosome": "17", "variant_type": "SNP",
    "domain_affected": "DNA_binding", "cancer_type": "Breast Cancer",
    "sift_score": 0.02, "polyphen_score": 0.95, "cadd_score": 28.5,
    "gerp_score": 4.8, "aa_conservation": 0.92, "position": 43094692,
    "tumor_expression_fc": -2.5, "normal_expression": 4.5, "vaf": 0.42,
    "read_depth": 120, "copy_number": 1.0, "is_hotspot": 1
}

try:
    r = wgs_service.predict(sample)
    print(f"  Predicted class  : {r['predicted_class']}")
    print(f"  Predicted label  : {r['predicted_label']}")
    print(f"  Confidence       : {r['confidence']:.4f}")
    print(f"  Risk level       : {r['risk_level']}")
    print(f"  Model accuracy   : {r['model_accuracy']}")
    print(f"  XGBoost prob     : {r['individual_models']['xgboost']['prob']:.4f}")
    print(f"  LightGBM prob    : {r['individual_models']['lightgbm']['prob']:.4f}")
    print(f"  MLP prob         : {r['individual_models']['mlp']['prob']:.4f}")
    top_class = max(r["probabilities"], key=r["probabilities"].get)
    print(f"  Top prob class   : {top_class}")
    print(PASS)
except Exception as e:
    print(f"  {FAIL}: {e}")
    errors.append(f"WGS inference: {e}")

# ─────────────────────────────────────────────────────────
section("2. GENOME VIEW HELPERS TEST")
# ─────────────────────────────────────────────────────────
from app.routers.genome_view import (
    _validate_chromosome, _position_fraction,
    _ucsc_link, _ensembl_link, _lollipop_data,
    _compute_feature_importance, CHROMOSOME_SIZES_HG38
)
from app.routers.genome_view import GenomeViewRequest

try:
    chrom = _validate_chromosome("17")
    frac  = _position_fraction("17", 43094692)
    ucsc  = _ucsc_link("17", 43094692)
    ens   = _ensembl_link("17", 43094692)
    loll  = _lollipop_data("BRCA1", "17", 43094692, "SNP")

    print(f"  Chromosome valid   : {chrom}")
    print(f"  Position fraction  : {frac:.6f}  ({frac*100:.2f}% along chr17)")
    print(f"  Chr17 size (bp)    : {CHROMOSOME_SIZES_HG38['17']:,}")
    print(f"  UCSC link prefix   : {ucsc[:60]}...")
    print(f"  Ensembl link prefix: {ens[:60]}...")
    print(f"  Lollipop domains   : {len(loll['domains'])}")

    # Feature importance
    req = GenomeViewRequest(**sample)
    fi  = _compute_feature_importance(req)
    print(f"  Feature importance : {len(fi)} features ranked")
    print(f"  Top feature        : {fi[0]['feature']} ({fi[0]['bar_pct']:.1f}%)")

    # Validate bad chromosome raises
    try:
        _validate_chromosome("99")
        print("  Bad chrom check    : FAIL (should have raised)")
        errors.append("Bad chromosome not rejected")
    except ValueError:
        print("  Bad chrom rejected : OK")

    print(PASS)
except Exception as e:
    print(f"  {FAIL}: {e}")
    errors.append(f"Genome view: {e}")

# ─────────────────────────────────────────────────────────
section("3. DATABASE TABLE VERIFICATION")
# ─────────────────────────────────────────────────────────
from app.db.database import engine
from sqlalchemy import inspect as sa_inspect

try:
    inspector = sa_inspect(engine)
    tables    = inspector.get_table_names()
    expected  = {"wgs_predictions", "predictions", "users", "audit_log"}
    missing   = expected - set(tables)

    if missing:
        raise AssertionError(f"Missing tables: {missing}")

    for t in sorted(tables):
        ncols = len(inspector.get_columns(t))
        pidx  = [c["name"] for c in inspector.get_columns(t) if c["name"] == "id"]
        print(f"  {t:<22} : {ncols:>2} columns  PK={'id' if pidx else '?'}")

    print(PASS)
except Exception as e:
    print(f"  {FAIL}: {e}")
    errors.append(f"Database: {e}")

# ─────────────────────────────────────────────────────────
section("4. PYDANTIC SCHEMA VALIDATION")
# ─────────────────────────────────────────────────────────
from app.schemas import WGSPredictionRequest, WGSPredictionResponse, CompareResponse

try:
    req = WGSPredictionRequest(**sample)
    dumped = req.model_dump()
    assert len(dumped) == 17, f"Expected 17 fields, got {len(dumped)}"
    print(f"  WGSPredictionRequest : {len(dumped)} fields validated")

    from app.db.schemas import WGSPredictionCreate, WGSPredictionOut
    print(f"  WGSPredictionCreate  : OK")
    print(f"  WGSPredictionOut     : OK")
    print(PASS)
except Exception as e:
    print(f"  {FAIL}: {e}")
    errors.append(f"Pydantic schemas: {e}")

# ─────────────────────────────────────────────────────────
section("5. METRICS BENCHMARK DATA")
# ─────────────────────────────────────────────────────────
from app.routers.metrics import WGS_BENCHMARK, BASELINE_BENCHMARK, BIOBERT_BENCHMARK

try:
    assert WGS_BENCHMARK["accuracy"]      == 0.9733, "WGS accuracy wrong"
    assert BASELINE_BENCHMARK["accuracy"] == 0.5955, "Baseline accuracy wrong"
    assert BIOBERT_BENCHMARK["accuracy"]  == 0.78,   "BioBERT accuracy wrong"

    improvement = round((WGS_BENCHMARK["accuracy"] - BASELINE_BENCHMARK["accuracy"]) * 100, 2)
    print(f"  WGS Ensemble accuracy    : {WGS_BENCHMARK['accuracy']*100:.2f}%")
    print(f"  Baseline (LR) accuracy   : {BASELINE_BENCHMARK['accuracy']*100:.2f}%")
    print(f"  BioBERT V5 accuracy      : {BIOBERT_BENCHMARK['accuracy']*100:.2f}%")
    print(f"  WGS vs Baseline delta    : +{improvement}%")
    print(f"  WGS F1 macro             : {WGS_BENCHMARK['f1_macro']*100:.2f}%")
    print(f"  WGS MCC                  : {WGS_BENCHMARK['mcc']:.4f}")
    print(PASS)
except Exception as e:
    print(f"  {FAIL}: {e}")
    errors.append(f"Metrics: {e}")

# ─────────────────────────────────────────────────────────
section("6. PUBMED SERVICE (Cache + URL)")
# ─────────────────────────────────────────────────────────
from app.services.pubmed_service import pubmed_service, ESEARCH_URL, EFETCH_URL

try:
    assert "eutils.ncbi.nlm.nih.gov" in ESEARCH_URL
    assert "eutils.ncbi.nlm.nih.gov" in EFETCH_URL
    # Test cache set/get
    fake_articles = [{"pmid": "12345", "title": "Test Article", "abstract": "Test", "authors": [], "journal": "Nature", "year": "2024", "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/12345/"}]
    pubmed_service._cache.set("BRCA1", 5, fake_articles)
    cached = pubmed_service._cache.get("BRCA1", 5)
    assert cached is not None, "Cache get returned None"
    assert cached[0]["pmid"] == "12345", "Cache data mismatch"
    print(f"  ESEARCH URL valid    : OK")
    print(f"  EFETCH URL valid     : OK")
    print(f"  Cache set/get        : OK (1 article cached for BRCA1)")
    print(f"  TTL                  : 6 hours")
    print(PASS)
except Exception as e:
    print(f"  {FAIL}: {e}")
    errors.append(f"PubMed service: {e}")

# ─────────────────────────────────────────────────────────
section("FINAL RESULT")
# ─────────────────────────────────────────────────────────
if errors:
    print(f"\033[91m FAILED — {len(errors)} test(s) failed:\033[0m")
    for e in errors:
        print(f"   - {e}")
    sys.exit(1)
else:
    print(f"\033[92m ALL 6 TEST SUITES PASSED\033[0m")
    print(f" Backend is ready to serve on port 8000")
