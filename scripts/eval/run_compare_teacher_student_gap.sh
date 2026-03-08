#!/bin/bash
# =============================================================================
# Compare Teacher (Gemma2 Reranker) vs Student (BGE-M3) Gap
# =============================================================================
#
# This script evaluates and compares:
#   - Student Model: BGE-M3 as a dense retriever
#   - Teacher Model: Gemma2 as a reranker on top of BGE-M3 retrieval
#
# The "gap" shows how much the teacher improves over the student, indicating
# the potential benefit of knowledge distillation.
#
# Usage:
#   ./run_compare_teacher_student_gap.sh
#
# =============================================================================

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

# Data directory (update this path as needed)
DATA_DIR="/home/ubuntu/fine_tune_evaluate/data"

# Datasets to evaluate
DATASETS=(
    "multi_cpr_ecom"
    "multi_cpr_medical"
    "cure_v1_en"
)

# Model configuration
RETRIEVER_MODEL="BAAI/bge-m3"
RERANKER_MODEL="gemma2"

# Inference configuration
RETRIEVAL_TOP_K=100      # Number of candidates to retrieve
RERANK_TOP_K=100         # Number of candidates to rerank
RETRIEVER_BATCH_SIZE=64  # Batch size for retriever
RERANKER_BATCH_SIZE=16   # Batch size for reranker (smaller due to model size)
QUANTIZE="none"          # Quantization: none, int8, int4

# Output configuration
OUTPUT_DIR="${PROJECT_DIR}/results/teacher_student_gap"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_FILE="${OUTPUT_DIR}/gap_results_${TIMESTAMP}.json"

# =============================================================================
# Step 1: Convert qrels TSV to JSONL format
# =============================================================================
echo "=============================================="
echo "Step 1: Converting qrels TSV to JSONL format"
echo "=============================================="

for dataset in "${DATASETS[@]}"; do
    QRELS_TSV="${DATA_DIR}/${dataset}/qrels_test.tsv"
    RELEVANCE_JSONL="${DATA_DIR}/${dataset}/relevance.jsonl"

    if [ -f "$QRELS_TSV" ]; then
        if [ -f "$RELEVANCE_JSONL" ]; then
            echo "  [${dataset}] relevance.jsonl already exists, skipping conversion"
        else
            echo "  [${dataset}] Converting ${QRELS_TSV} to ${RELEVANCE_JSONL}"
            python "${SCRIPT_DIR}/convert_qrels_tsv_to_jsonl.py" \
                --data-dir "$DATA_DIR" \
                --datasets "$dataset" \
                --qrels-file "qrels_test.tsv" \
                --output-file "relevance.jsonl"
        fi
    else
        echo "  [${dataset}] Warning: ${QRELS_TSV} not found"
    fi
done

echo ""

# =============================================================================
# Step 2: Run Teacher vs Student Gap Evaluation
# =============================================================================
echo "=============================================="
echo "Step 2: Evaluating Teacher vs Student Gap"
echo "=============================================="
echo ""
echo "Configuration:"
echo "  Retriever (Student): ${RETRIEVER_MODEL}"
echo "  Reranker (Teacher):  ${RERANKER_MODEL}"
echo "  Retrieval Top-K:     ${RETRIEVAL_TOP_K}"
echo "  Rerank Top-K:        ${RERANK_TOP_K}"
echo "  Quantization:        ${QUANTIZE}"
echo "  Datasets:            ${DATASETS[*]}"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run evaluation
python "${SCRIPT_DIR}/evaluate_reranker.py" \
    --retriever-model "$RETRIEVER_MODEL" \
    --reranker-model "$RERANKER_MODEL" \
    --data-dir "$DATA_DIR" \
    --datasets "${DATASETS[@]}" \
    --retrieval-top-k "$RETRIEVAL_TOP_K" \
    --rerank-top-k "$RERANK_TOP_K" \
    --retriever-batch-size "$RETRIEVER_BATCH_SIZE" \
    --reranker-batch-size "$RERANKER_BATCH_SIZE" \
    --quantize "$QUANTIZE" \
    --output "$OUTPUT_FILE"

echo ""
echo "=============================================="
echo "Evaluation Complete!"
echo "=============================================="
echo "Results saved to: ${OUTPUT_FILE}"
