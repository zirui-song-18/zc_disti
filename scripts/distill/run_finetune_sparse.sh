#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
EVAL_SCRIPT="$SCRIPT_DIR/../eval/evaluate_model.py"

INPUT_DIR="$PROJECT_DIR/artifacts/teacher-score-gemma2-seeded"
OUTPUT_DIR="$PROJECT_DIR/artifacts/models/distilled-sparse-multilingual-500steps-seeded-pairwise-05-bi-encoder"
EVAL_DATA_DIR="$PROJECT_DIR/data/eval"
RESULTS_FILE="$OUTPUT_DIR/finetune_results.json"

# MODEL_NAME="opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte"
MODEL_NAME="opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
NUM_GPUS=4

# Adaptive regularizer settings
ADAPTIVE_REGULARIZER=true
DOCUMENT_REGULARIZER_WEIGHT=0.2

# Dataset configurations: "model_subdir|eval_dataset_name"
# - model_subdir: used for training data path and output model directory
# - eval_dataset_name: used for evaluation data directory under data/eval/
declare -a DATASET_CONFIGS=(
    "aila-casedocs|AILA_casedocs"
    "financebench|financebench"
    "finqa|finqa"
    "hc3finance|HC3Finance"
    "legalquad|LegalQuAD"
    "legal-summ|legal_summarization"
    "multi-cpr-medical|multi-cpr-medical"
    "multi-cpr-video|multi-cpr-video"
    "esci|esci"
    "multi-cpr-ecom|multi-cpr-ecom"
    "cure_v1|CUREv1_en"

)

mkdir -p "$OUTPUT_DIR"

# Initialize results JSON
echo '{"results": []}' > "$RESULTS_FILE"

# Function to run evaluation and extract metrics
# Usage: run_eval <model_path> <dataset> <output_json>
run_eval() {
    local model_path="$1"
    local dataset="$2"
    local output_json="$3"

    python "$EVAL_SCRIPT" \
        --model-path "$model_path" \
        --data-dir "$EVAL_DATA_DIR" \
        --datasets "$dataset" \
        --sparse \
        --symmetric \
        --batch-size 16 \
        --output "$output_json"
}

# Function to extract metric from eval JSON
# Usage: extract_metric <json_file> <dataset> <metric>
extract_metric() {
    local json_file="$1"
    local dataset="$2"
    local metric="$3"
    python3 -c "
import json
with open('$json_file') as f:
    data = json.load(f)
print(data['datasets']['$dataset']['$metric'])
"
}

# Function to compute percentage change
# Usage: compute_change <before> <after>
compute_change() {
    local before="$1"
    local after="$2"
    python3 -c "
before = $before
after = $after
if before > 0:
    change = (after - before) / before * 100
else:
    change = 0.0
print(f'{change:.2f}')
"
}

# Function to append result to JSON file
# Usage: append_result <dataset> <before_ndcg> <after_ndcg> <ndcg_change> <before_recall> <after_recall> <recall_change>
append_result() {
    local dataset="$1"
    local before_ndcg="$2"
    local after_ndcg="$3"
    local ndcg_change="$4"
    local before_recall="$5"
    local after_recall="$6"
    local recall_change="$7"

    python3 -c "
import json
with open('$RESULTS_FILE', 'r') as f:
    data = json.load(f)
data['results'].append({
    'dataset': '$dataset',
    'before': {'ndcg@10': $before_ndcg, 'recall@10': $before_recall},
    'after': {'ndcg@10': $after_ndcg, 'recall@10': $after_recall},
    'change': {'ndcg@10': $ndcg_change, 'recall@10': $recall_change}
})
with open('$RESULTS_FILE', 'w') as f:
    json.dump(data, f, indent=2)
"
}

echo "========================================"
echo "Sparse Fine-tuning with Evaluation"
echo "========================================"
echo "Base model: $MODEL_NAME"
echo "Adaptive regularizer: $ADAPTIVE_REGULARIZER"
if [ "$ADAPTIVE_REGULARIZER" = true ]; then
    echo "  ratio: $DOCUMENT_REGULARIZER_WEIGHT"
fi
echo "========================================"
echo ""

for config in "${DATASET_CONFIGS[@]}"; do
    IFS='|' read -r dataset eval_dataset <<< "$config"

    echo ""
    echo "########################################"
    echo "# Dataset: $dataset (eval: $eval_dataset)"
    echo "########################################"

    BEFORE_EVAL_JSON="$OUTPUT_DIR/${dataset}_eval_before.json"
    AFTER_EVAL_JSON="$OUTPUT_DIR/${dataset}_eval_after.json"

    # ----------------------------------------
    # Step 1: Evaluate BEFORE fine-tuning
    # ----------------------------------------
    echo ""
    echo "[1/3] Evaluating base model BEFORE fine-tuning..."
    run_eval "$MODEL_NAME" "$eval_dataset" "$BEFORE_EVAL_JSON"

    BEFORE_NDCG=$(extract_metric "$BEFORE_EVAL_JSON" "$eval_dataset" "ndcg@10")
    BEFORE_RECALL=$(extract_metric "$BEFORE_EVAL_JSON" "$eval_dataset" "recall@10")
    echo "  BEFORE - NDCG@10: $BEFORE_NDCG, Recall@10: $BEFORE_RECALL"

    # ----------------------------------------
    # Step 2: Fine-tune
    # ----------------------------------------
    echo ""
    echo "[2/3] Fine-tuning on $dataset..."

    FINETUNE_ARGS=(
        --dataset "$dataset"
        --adaptive_temperature # adaptive_temperature per_query_normalize
        --teacher_score_scale_factor 2.0
        --rank_loss pairwise # listwise pairwise
        --rank_loss_weight 0.5
        --symmetric
        --query_regularizer_weight 3e-5
        --data_path "$INPUT_DIR/${dataset}.json"
        --model_name "$MODEL_NAME"
        --output_dir "$OUTPUT_DIR/${dataset}"
        --train_batch_size 4
        --gradient_accumulation_steps 4
        --max_steps 500
        --skip_eval
    )

    if [ "$ADAPTIVE_REGULARIZER" = true ]; then
        FINETUNE_ARGS+=(
            --adaptive_regularizer
            --document_regularizer_weight "$DOCUMENT_REGULARIZER_WEIGHT"
        )
    fi

    torchrun --nproc_per_node="$NUM_GPUS" "$SCRIPT_DIR/finetune_sparse.py" "${FINETUNE_ARGS[@]}"

    # ----------------------------------------
    # Step 3: Evaluate AFTER fine-tuning
    # ----------------------------------------
    echo ""
    echo "[3/3] Evaluating fine-tuned model AFTER training..."
    run_eval "$OUTPUT_DIR/${dataset}" "$eval_dataset" "$AFTER_EVAL_JSON"

    AFTER_NDCG=$(extract_metric "$AFTER_EVAL_JSON" "$eval_dataset" "ndcg@10")
    AFTER_RECALL=$(extract_metric "$AFTER_EVAL_JSON" "$eval_dataset" "recall@10")
    echo "  AFTER - NDCG@10: $AFTER_NDCG, Recall@10: $AFTER_RECALL"

    # ----------------------------------------
    # Compute and record changes
    # ----------------------------------------
    # NDCG_CHANGE=$(compute_change "$BEFORE_NDCG" "$AFTER_NDCG")
    # RECALL_CHANGE=$(compute_change "$BEFORE_RECALL" "$AFTER_RECALL")

    # echo ""
    # echo "  >>> IMPROVEMENT <<<"
    # echo "  NDCG@10:   $BEFORE_NDCG -> $AFTER_NDCG (${NDCG_CHANGE}%)"
    # echo "  Recall@10: $BEFORE_RECALL -> $AFTER_RECALL (${RECALL_CHANGE}%)"

    # Append to results file
    # append_result "$dataset" "$BEFORE_NDCG" "$AFTER_NDCG" "$NDCG_CHANGE" "$BEFORE_RECALL" "$AFTER_RECALL" "$RECALL_CHANGE"
    append_result "$dataset" 0.0 "$AFTER_NDCG" 0.0 0.0 "$AFTER_RECALL" 0.0

    echo ""
done

# ----------------------------------------
# Print final summary
# ----------------------------------------
echo ""
echo "========================================"
echo "FINAL SUMMARY"
echo "========================================"
python3 -c "
import json
with open('$RESULTS_FILE') as f:
    data = json.load(f)

print(f\"{'Dataset':<20} {'NDCG@10 Before':>14} {'NDCG@10 After':>14} {'Change':>10} {'Recall@10 Before':>16} {'Recall@10 After':>16} {'Change':>10}\")
print('-' * 110)

total_ndcg_change = 0
total_recall_change = 0
n = len(data['results'])

for r in data['results']:
    ds = r['dataset']
    nb = r['before']['ndcg@10']
    na = r['after']['ndcg@10']
    nc = r['change']['ndcg@10']
    rb = r['before']['recall@10']
    ra = r['after']['recall@10']
    rc = r['change']['recall@10']
    print(f\"{ds:<20} {nb:>14.4f} {na:>14.4f} {nc:>9.2f}% {rb:>16.4f} {ra:>16.4f} {rc:>9.2f}%\")
    total_ndcg_change += nc
    total_recall_change += rc

print('-' * 110)
if n > 0:
    print(f\"{'AVERAGE':<20} {'':<14} {'':<14} {total_ndcg_change/n:>9.2f}% {'':<16} {'':<16} {total_recall_change/n:>9.2f}%\")
"

echo ""
echo "Done. Models saved to: $OUTPUT_DIR"
echo "Results saved to: $RESULTS_FILE"
