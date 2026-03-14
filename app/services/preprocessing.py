"""
==============================================================================
  Text Preprocessing Service
==============================================================================
  Replicates the exact preprocessing steps used during training so that
  inference inputs are prepared identically. Any mismatch between training
  and inference preprocessing will silently degrade accuracy.
==============================================================================
"""

import re


def clean_text(text: str) -> str:
    """
    Lightweight cleaning matching the training pipeline.

    Steps:
        1. Lowercase
        2. Strip everything except letters, digits, spaces
        3. Collapse multiple whitespace → single space, strip edges
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_biobert_input(gene: str, variation: str, clinical_text: str) -> str:
    """
    Build the structured input string expected by BioBERT V3.

    Format: "Gene: {gene} Variation: {variation} Clinical Text: {text}"

    This MUST match the `build_input_text()` used during training
    in biobert_training_colab_v3.py.
    """
    gene = gene.strip()
    variation = variation.strip()
    text = clean_text(clinical_text)
    return f"Gene: {gene} Variation: {variation} Clinical Text: {text}"


def build_baseline_input(gene: str, variation: str, clinical_text: str) -> str:
    """
    Build the combined text for the baseline TF-IDF model.

    Must match the `combine_text()` function from preprocess_pipeline.py:
        "Gene Variation cleaned_text"
    """
    gene = gene.strip()
    variation = variation.strip()
    text = clean_text(clinical_text)
    return f"{gene} {variation} {text}"


def head_tail_truncate(text: str, max_words: int = 400) -> str:
    """
    Word-level head + tail truncation for long documents.

    Mirrors the training pipeline's strategy: keep the first and last
    portions of the text to preserve context-rich intro and conclusion.
    """
    words = text.split()
    if len(words) <= max_words:
        return text
    half = max_words // 2
    return " ".join(words[:half] + words[-half:])
