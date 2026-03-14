import os
import sys

# Add current directory to path
sys.path.append(os.getcwd())

from app.services.wgs_service import wgs_service

def test_neutral():
    features = {
        "gene": "TP53",
        "chromosome": "17",
        "variant_type": "SNP",
        "cancer_type": "Lung Adenocarcinoma",
        "domain_affected": "DNA_binding",
        "position": 7676594,
        "sift_score": 1.0,           # Benign/Tolerated
        "polyphen_score": 0.0,       # Benign
        "cadd_score": 1.0,           # Very low impact
        "gerp_score": -10.0,         # Very low conservation
        "aa_conservation": 0.0,      # No conservation
        "tumor_expression_fc": 0.0,  # No expression change
        "normal_expression": 4.5,
        "vaf": 0.01,                 # Low allele frequency
        "read_depth": 100,
        "copy_number": 2.0,
        "is_hotspot": 0              # Not a hotspot
    }
    
    if not wgs_service.is_loaded:
        print("Model not loaded!")
        return

    result = wgs_service.predict(features)
    print(f"Neutral Input Result:")
    print(f"  Label: {result['predicted_label']}")
    print(f"  Risk: {result['risk_level']}")
    print(f"  Confidence: {result['confidence']}")
    print(f"  Probabilities: {result['probabilities']}")

def test_oncogenic():
    features = {
        "gene": "TP53",
        "chromosome": "17",
        "variant_type": "SNP",
        "cancer_type": "Lung Adenocarcinoma",
        "domain_affected": "DNA_binding",
        "position": 7676594,
        "sift_score": 0.0,           # Highly damaging
        "polyphen_score": 1.0,       # Highly damaging
        "cadd_score": 35.0,          # High impact
        "gerp_score": 6.0,           # High conservation
        "aa_conservation": 1.0,      # High conservation
        "tumor_expression_fc": 5.0,  # High expression change
        "normal_expression": 4.5,
        "vaf": 0.85,                 # High allele frequency
        "read_depth": 500,
        "copy_number": 4.0,          # Amplification
        "is_hotspot": 1              # Hotspot
    }
    
    result = wgs_service.predict(features)
    print(f"\nOncogenic Input Result:")
    print(f"  Label: {result['predicted_label']}")
    print(f"  Risk: {result['risk_level']}")
    print(f"  Confidence: {result['confidence']}")

if __name__ == "__main__":
    test_neutral()
    test_oncogenic()
