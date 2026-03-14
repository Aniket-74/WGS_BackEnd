"""
Live HTTP API test suite for GeneMutate AI backend.
Run AFTER the server is already started on port 8000.
"""
import urllib.request
import urllib.error
import json
import sys

BASE = "http://localhost:8000"

WGS_PAYLOAD = {
    "gene": "BRCA1", "chromosome": "17", "variant_type": "SNP",
    "domain_affected": "DNA_binding", "cancer_type": "Breast Cancer",
    "sift_score": 0.02, "polyphen_score": 0.95, "cadd_score": 28.5,
    "gerp_score": 4.8, "aa_conservation": 0.92, "position": 43094692,
    "tumor_expression_fc": -2.5, "normal_expression": 4.5, "vaf": 0.42,
    "read_depth": 120, "copy_number": 1.0, "is_hotspot": 1
}

GENOME_PAYLOAD = dict(WGS_PAYLOAD)
GENOME_PAYLOAD["predicted_class"] = "Likely Loss-of-Function"
GENOME_PAYLOAD["confidence"] = 0.97

results = []


def api(method, path, body=None):
    url = BASE + path
    try:
        data = json.dumps(body).encode() if body else None
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"} if data else {},
            method=method
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body_text = e.read().decode()
        return e.code, {"error": body_text}
    except Exception as e:
        return 0, {"error": str(e)}


def check(label, method, path, body=None, expect_key=None, expect_status=200):
    status, data = api(method, path, body)
    ok = status == expect_status
    if ok and expect_key:
        ok = expect_key in data
    results.append((label, ok, status))
    return data


SEP = "=" * 60

print(SEP)
print("  GeneMutate AI — Live HTTP API Test Suite")
print(SEP)

# ─── 1. Root ─────────────────────────────────────────────────
print("\n[1] Root & Health")
r = check("GET /", "GET", "/")
if r:
    print("  main_model :", r.get("main_model"))
    print("  accuracy   :", r.get("accuracy"))

r = check("GET /api/health/", "GET", "/api/health/")
if r and "models" in r:
    m = r["models"]
    wgs_ok  = m.get("wgs_ensemble", {}).get("loaded", False)
    base_ok = m.get("baseline_logreg", {}).get("loaded", False)
    db_ok   = r.get("database", {}).get("connected", False)
    print("  status     :", r.get("status"))
    print("  wgs_loaded :", wgs_ok)
    print("  base_loaded:", base_ok)
    print("  db_ok      :", db_ok)
    print("  api_version:", r.get("api_version"))

r = check("GET /api/health/ping", "GET", "/api/health/ping")
if r:
    print("  ping       :", r.get("status"))

# ─── 2. WGS Prediction (main model) ──────────────────────────
print("\n[2] WGS Ensemble Prediction (Main Model)")
r = check("POST /api/predict/wgs", "POST", "/api/predict/wgs", WGS_PAYLOAD, expect_key="prediction")
if r and "prediction" in r:
    p = r["prediction"]
    print("  class      :", p.get("predicted_class"), "—", p.get("predicted_label"))
    print("  confidence :", p.get("confidence"))
    print("  risk       :", p.get("risk_level"))
    print("  model      :", p.get("model_used"))
    print("  accuracy   :", p.get("model_accuracy"))
    im = p.get("individual_models", {})
    print("  xgb_prob   :", im.get("xgboost", {}).get("prob"))
    print("  lgb_prob   :", im.get("lightgbm", {}).get("prob"))
    print("  mlp_prob   :", im.get("mlp", {}).get("prob"))

# ─── 3. Compare Stats ─────────────────────────────────────────
print("\n[3] Comparison Stats")
r = check("GET /api/predict/comparison-stats", "GET", "/api/predict/comparison-stats")
if r and "models" in r:
    for m in r["models"]:
        print("  model  :", m.get("name"), "—", m.get("accuracy"), "%")
    print("  best   :", r.get("best_model"))
    print("  dataset:", r.get("dataset_size"), "samples")

# ─── 4. Genome View ──────────────────────────────────────────
print("\n[4] Genome View — Variant")
r = check("POST /api/genome-view/variant", "POST", "/api/genome-view/variant", GENOME_PAYLOAD, expect_key="variant")
if r and "variant" in r:
    v  = r["variant"]
    fi = r.get("feature_importance", [])
    el = r.get("external_links", {})
    print("  position  :", v.get("position_formatted"))
    print("  pos_pct   :", v.get("position_pct"), "% along chr17")
    print("  chrom_size:", str(v.get("chrom_size_bp")) + " bp")
    ucsc = el.get("ucsc_browser", "")
    print("  ucsc_url  :", ucsc[:70] + "...")
    print("  flags     :", r.get("pathogenicity_flags"))
    print("  top_feat  :", fi[0].get("feature") if fi else "N/A", "-", fi[0].get("bar_pct") if fi else "")
    print("  feat_count:", len(fi))

# ─── 5. UCSC Link Builder ────────────────────────────────────
print("\n[5] UCSC Link Builder")
r = check("GET /api/genome-view/ucsc-link", "GET",
          "/api/genome-view/ucsc-link?chromosome=17&position=43094692&window=5000")
if r:
    print("  region    :", r.get("region"))
    print("  build     :", r.get("reference_build"))

# ─── 6. Chromosomes ──────────────────────────────────────────
print("\n[6] Chromosome Reference Data")
r = check("GET /api/genome-view/chromosomes", "GET", "/api/genome-view/chromosomes")
if r:
    chroms = r.get("chromosomes", [])
    total  = r.get("total_genome_bp", 0)
    print("  count     :", len(chroms), "chromosomes")
    print("  total_bp  :", f"{total:,}")
    print("  chr17_size:", next((c["size_bp"] for c in chroms if c["id"] == "17"), "?"))

# ─── 7. Metrics ──────────────────────────────────────────────
print("\n[7] Model Metrics")
r = check("GET /api/metrics/", "GET", "/api/metrics/")
if r and "metrics" in r:
    wgs  = r["metrics"].get("wgs", {})
    base = r["metrics"].get("baseline", {})
    bio  = r["metrics"].get("biobert", {})
    print("  WGS acc   :", wgs.get("accuracy"))
    print("  Base acc  :", base.get("accuracy"))
    print("  BERT acc  :", bio.get("accuracy"))
    print("  Best model:", r.get("best_model"))

r = check("GET /api/metrics/comparison", "GET", "/api/metrics/comparison")
if r and "chart_data" in r:
    print("  chart rows:", len(r["rows"]))
    for row in r["rows"][:3]:
        print("   ", row)

# ─── 8. History Stats ────────────────────────────────────────
print("\n[8] History Stats")
r = check("GET /api/history/stats", "GET", "/api/history/stats")
if r:
    print("  total_preds   :", r.get("total_predictions"))
    print("  wgs_preds     :", r.get("wgs_predictions"))
    print("  by_risk       :", r.get("by_risk"))

r = check("GET /api/history/wgs", "GET", "/api/history/wgs?page=1&per_page=5")
if r:
    print("  wgs_history   :", r.get("total"), "records")

# ─── 9. PubMed ───────────────────────────────────────────────
print("\n[9] PubMed Cache (no live NCBI call)")
_, data = api("DELETE", "/api/pubmed/cache?gene=BRCA1")
print("  cache clear:", data.get("success"))

# ─── SUMMARY ─────────────────────────────────────────────────
print()
print(SEP)
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
total  = len(results)

for label, ok, status in results:
    sym = "OK  " if ok else "FAIL"
    print(f"  {sym}  [{status}]  {label}")

print()
if failed == 0:
    print(f"  ALL {total} API TESTS PASSED")
else:
    print(f"  {passed}/{total} passed — {failed} FAILED")
    sys.exit(1)
