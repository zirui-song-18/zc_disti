#!/usr/bin/env python3
"""Evaluate reranker models on information retrieval datasets.

This script evaluates a two-stage retrieval pipeline:
1. First-stage: Dense retrieval using an embedding model (e.g., BGE-M3)
2. Second-stage: Reranking using a cross-encoder model (e.g., Gemma2 reranker)

This allows comparing:
- Student model (BGE-M3) retrieval performance
- Teacher model (Gemma2) reranking performance on top of student retrieval

Metrics computed:
- NDCG@10: Normalized Discounted Cumulative Gain at rank 10
- MRR@10: Mean Reciprocal Rank at rank 10
- Recall@10: Fraction of relevant documents retrieved in the top 10

Usage:
    python evaluate_reranker.py \
        --retriever-model BAAI/bge-m3 \
        --reranker-model gemma2 \
        --data-dir /path/to/data \
        --datasets dataset1 dataset2
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ============================================
# Reranker Model Configuration
# ============================================

RERANKER_MODEL_MAP = {
    "minicpm": "BAAI/bge-reranker-v2-minicpm-layerwise",
    "gemma2": "BAAI/bge-reranker-v2.5-gemma2-lightweight",
}

RERANKER_PROMPT_MAP = {
    "minicpm": "Given a query A and a passage B, determine whether the passage contains an answer to the query by providing a prediction of either 'Yes' or 'No'.",
    "gemma2": "Predict whether passage B contains an answer to query A.",
}


# ============================================
# Data Loading
# ============================================

def load_eval_data(data_dir: Path, dataset_name: str) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load evaluation data (corpus, queries, qrels) for test set."""
    dataset_dir = data_dir / dataset_name

    # Load corpus
    corpus = {}
    corpus_path = dataset_dir / "corpus.jsonl"
    if corpus_path.exists():
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line.strip())
                doc_id = doc.get("_id") or doc.get("id")
                text = doc.get("text", "")
                title = doc.get("title", "")
                corpus[doc_id] = f"{title} {text}".strip() if title else text
    else:
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    # Load queries
    queries = {}
    queries_path = dataset_dir / "queries.jsonl"
    if queries_path.exists():
        with open(queries_path, "r", encoding="utf-8") as f:
            for line in f:
                query = json.loads(line.strip())
                query_id = query.get("_id") or query.get("id")
                queries[query_id] = query["text"]
    else:
        raise FileNotFoundError(f"Queries file not found: {queries_path}")

    # Load qrels/relevance
    qrels = {}
    relevance_path = dataset_dir / "relevance.jsonl"
    if relevance_path.exists():
        with open(relevance_path, "r", encoding="utf-8") as f:
            for line in f:
                rel_data = json.loads(line.strip())
                qid = str(rel_data["query-id"])
                did = str(rel_data["corpus-id"])
                score = int(rel_data["score"])
                if qid not in qrels:
                    qrels[qid] = {}
                qrels[qid][did] = score
    else:
        raise FileNotFoundError(f"Relevance file not found: {relevance_path}")

    return queries, corpus, qrels


# ============================================
# Retriever (First Stage)
# ============================================

class DenseRetriever:
    """Dense retriever using sentence-transformers."""

    def __init__(self, model_path: str, max_seq_length: int = 4096):
        print(f"Loading retriever model: {model_path}")
        self.model = SentenceTransformer(model_path, trust_remote_code=True)
        self.model.max_seq_length = max_seq_length
        self.corpus_embeddings = None
        self.corpus_ids = None

    def index_corpus(self, corpus: Dict[str, str], batch_size: int = 64):
        """Index corpus documents."""
        print(f"Indexing {len(corpus)} documents...")
        self.corpus_ids = list(corpus.keys())
        corpus_texts = [corpus[doc_id] for doc_id in self.corpus_ids]

        # Use multi-GPU if available
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            pool = self.model.start_multi_process_pool(
                target_devices=[f"cuda:{i}" for i in range(num_gpus)]
            )
            self.corpus_embeddings = self.model.encode(
                corpus_texts,
                pool=pool,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            self.model.stop_multi_process_pool(pool)
        else:
            self.corpus_embeddings = self.model.encode(
                corpus_texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

        self.corpus_embeddings = torch.tensor(self.corpus_embeddings)

    def retrieve(self, queries: Dict[str, str], top_k: int = 100, batch_size: int = 64) -> Dict[str, List[Tuple[str, float]]]:
        """Retrieve top-k documents for each query."""
        print(f"Retrieving top-{top_k} for {len(queries)} queries...")
        query_ids = list(queries.keys())
        query_texts = [queries[qid] for qid in query_ids]

        # Encode queries
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            pool = self.model.start_multi_process_pool(
                target_devices=[f"cuda:{i}" for i in range(num_gpus)]
            )
            query_embeddings = self.model.encode(
                query_texts,
                pool=pool,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            self.model.stop_multi_process_pool(pool)
        else:
            query_embeddings = self.model.encode(
                query_texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

        query_embeddings = torch.tensor(query_embeddings)

        # Compute similarities and get top-k
        results = {}
        similarities = query_embeddings @ self.corpus_embeddings.T

        for i, qid in enumerate(tqdm(query_ids, desc="Computing top-k")):
            scores = similarities[i].numpy()
            top_indices = scores.argsort()[::-1][:top_k]
            results[qid] = [(self.corpus_ids[idx], float(scores[idx])) for idx in top_indices]

        return results


# ============================================
# Reranker (Second Stage)
# ============================================

class Reranker:
    """Cross-encoder reranker using BGE reranker models."""

    def __init__(self, model_name: str = "gemma2", quantize: str = "none", max_length: int = 1024):
        self.model_name = model_name
        self.max_length = max_length

        model_path = RERANKER_MODEL_MAP[model_name]
        self.prompt = RERANKER_PROMPT_MAP[model_name]

        print(f"Loading reranker model: {model_path}")

        # Build model loading kwargs
        # Use eager attention to avoid flash_attn dependency
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto",
            "attn_implementation": "eager",  # Disable flash attention
        }
        if quantize == "int8":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantize == "int4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if model_name == "gemma2":
            self.tokenizer.padding_side = "right"

        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        self.model.eval()

    def _get_inputs(self, pairs: List[Tuple[str, str]]):
        """Prepare inputs for the reranker model."""
        sep = "\n"
        prompt_ids = self.tokenizer(self.prompt, return_tensors=None, add_special_tokens=False)["input_ids"]
        sep_ids = self.tokenizer(sep, return_tensors=None, add_special_tokens=False)["input_ids"]

        inputs = []
        query_lengths = []
        prompt_lengths = []

        for query, passage in pairs:
            query_inputs = self.tokenizer(
                f"A: {query}", return_tensors=None, add_special_tokens=False,
                max_length=self.max_length * 3 // 4, truncation=True,
            )
            passage_inputs = self.tokenizer(
                f"B: {passage}", return_tensors=None, add_special_tokens=False,
                max_length=self.max_length, truncation=True,
            )
            item = self.tokenizer.prepare_for_model(
                [self.tokenizer.bos_token_id] + query_inputs["input_ids"],
                sep_ids + passage_inputs["input_ids"],
                truncation="only_second",
                max_length=self.max_length,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                add_special_tokens=False,
            )
            item["input_ids"] = item["input_ids"] + sep_ids + prompt_ids
            item["attention_mask"] = [1] * len(item["input_ids"])
            inputs.append(item)
            query_lengths.append(len([self.tokenizer.bos_token_id] + query_inputs["input_ids"] + sep_ids))
            prompt_lengths.append(len(sep_ids + prompt_ids))

        padded = self.tokenizer.pad(
            inputs,
            padding=True,
            max_length=self.max_length + len(sep_ids) + len(prompt_ids),
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        return padded, query_lengths, prompt_lengths

    def _last_logit_pool(self, logits, attention_mask):
        """Pool the last token logits."""
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return logits[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = logits.shape[0]
        return torch.stack([logits[i, sequence_lengths[i]] for i in range(batch_size)], dim=0)

    @torch.no_grad()
    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str, float]],  # (doc_id, doc_text, retrieval_score)
        batch_size: int = 32,
    ) -> List[Tuple[str, float]]:
        """Rerank candidates for a single query.

        Returns:
            List of (doc_id, reranker_score) sorted by reranker_score descending
        """
        if not candidates:
            return []

        pairs = [(query, doc_text) for _, doc_text, _ in candidates]
        all_scores = []

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            inputs, query_lengths, prompt_lengths = self._get_inputs(batch)
            inputs = inputs.to(self.model.device)

            if self.model_name == "minicpm":
                outputs = self.model(**inputs, return_dict=True, cutoff_layers=[28])
                layer_scores = [s[:, -1].view(-1).float() for s in outputs[0]]
                batch_scores = layer_scores[-1].cpu().tolist()
            else:
                outputs = self.model(
                    **inputs,
                    return_dict=True,
                    cutoff_layers=[28],
                    compress_ratio=2,
                    compress_layer=[24, 40],
                    query_lengths=query_lengths,
                    prompt_lengths=prompt_lengths,
                )
                logits = self._last_logit_pool(outputs.logits[-1], outputs.attention_masks[-1])
                batch_scores = logits.cpu().float().tolist()

            all_scores.extend(batch_scores)

        # Combine with doc_ids and sort
        results = [(candidates[i][0], all_scores[i]) for i in range(len(candidates))]
        results.sort(key=lambda x: x[1], reverse=True)
        return results


# ============================================
# Metrics
# ============================================

def compute_ndcg(ranked_list: List[str], qrels: Dict[str, int], k: int = 10) -> float:
    """Compute NDCG@k."""
    dcg = 0.0
    for i, doc_id in enumerate(ranked_list[:k]):
        rel = qrels.get(doc_id, 0)
        dcg += (2 ** rel - 1) / math.log2(i + 2)

    # Compute ideal DCG
    ideal_rels = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(ranked_list: List[str], qrels: Dict[str, int], k: int = 10) -> float:
    """Compute MRR@k."""
    for i, doc_id in enumerate(ranked_list[:k]):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def compute_recall(ranked_list: List[str], qrels: Dict[str, int], k: int = 10) -> float:
    """Compute Recall@k."""
    relevant = set(doc_id for doc_id, rel in qrels.items() if rel > 0)
    if not relevant:
        return 0.0
    retrieved_relevant = sum(1 for doc_id in ranked_list[:k] if doc_id in relevant)
    return retrieved_relevant / len(relevant)


# ============================================
# Evaluation
# ============================================

@dataclass
class EvalResult:
    """Evaluation result container."""
    dataset: str
    model_type: str  # "retriever" or "reranker"
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_10: float
    num_queries: int
    num_corpus: int


def evaluate_retrieval_only(
    retriever: DenseRetriever,
    queries: Dict[str, str],
    corpus: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    dataset_name: str,
    top_k: int = 100,
    batch_size: int = 64,
) -> Tuple[EvalResult, Dict[str, List[Tuple[str, float]]]]:
    """Evaluate retrieval-only performance."""
    print(f"\n{'='*60}")
    print(f"Evaluating RETRIEVER on: {dataset_name}")
    print(f"{'='*60}")

    # Index corpus
    retriever.index_corpus(corpus, batch_size=batch_size)

    # Retrieve
    retrieval_results = retriever.retrieve(queries, top_k=top_k, batch_size=batch_size)

    # Compute metrics
    ndcg_scores = []
    mrr_scores = []
    recall_scores = []

    for qid, results in retrieval_results.items():
        if qid not in qrels:
            continue
        ranked_list = [doc_id for doc_id, _ in results]
        ndcg_scores.append(compute_ndcg(ranked_list, qrels[qid]))
        mrr_scores.append(compute_mrr(ranked_list, qrels[qid]))
        recall_scores.append(compute_recall(ranked_list, qrels[qid]))

    ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0
    mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
    recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0

    print(f"\nRetriever Results for {dataset_name}:")
    print(f"  NDCG@10:   {ndcg:.4f}")
    print(f"  MRR@10:    {mrr:.4f}")
    print(f"  Recall@10: {recall:.4f}")

    result = EvalResult(
        dataset=dataset_name,
        model_type="retriever",
        ndcg_at_10=ndcg,
        mrr_at_10=mrr,
        recall_at_10=recall,
        num_queries=len(queries),
        num_corpus=len(corpus),
    )

    return result, retrieval_results


def evaluate_with_reranker(
    reranker: Reranker,
    retrieval_results: Dict[str, List[Tuple[str, float]]],
    queries: Dict[str, str],
    corpus: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    dataset_name: str,
    rerank_top_k: int = 100,
    batch_size: int = 32,
) -> EvalResult:
    """Evaluate retrieval + reranking performance."""
    print(f"\n{'='*60}")
    print(f"Evaluating RERANKER on: {dataset_name}")
    print(f"{'='*60}")

    ndcg_scores = []
    mrr_scores = []
    recall_scores = []

    for qid in tqdm(queries.keys(), desc="Reranking queries"):
        if qid not in qrels or qid not in retrieval_results:
            continue

        query_text = queries[qid]
        candidates = [
            (doc_id, corpus[doc_id], score)
            for doc_id, score in retrieval_results[qid][:rerank_top_k]
            if doc_id in corpus
        ]

        if not candidates:
            continue

        reranked = reranker.rerank(query_text, candidates, batch_size=batch_size)
        ranked_list = [doc_id for doc_id, _ in reranked]

        ndcg_scores.append(compute_ndcg(ranked_list, qrels[qid]))
        mrr_scores.append(compute_mrr(ranked_list, qrels[qid]))
        recall_scores.append(compute_recall(ranked_list, qrels[qid]))

    ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0
    mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
    recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0

    print(f"\nReranker Results for {dataset_name}:")
    print(f"  NDCG@10:   {ndcg:.4f}")
    print(f"  MRR@10:    {mrr:.4f}")
    print(f"  Recall@10: {recall:.4f}")

    return EvalResult(
        dataset=dataset_name,
        model_type="reranker",
        ndcg_at_10=ndcg,
        mrr_at_10=mrr,
        recall_at_10=recall,
        num_queries=len(queries),
        num_corpus=len(corpus),
    )


def print_comparison(retriever_results: List[EvalResult], reranker_results: List[EvalResult]):
    """Print comparison of retriever vs reranker results."""
    print("\n" + "=" * 100)
    print("TEACHER vs STUDENT COMPARISON")
    print("=" * 100)
    print(f"\n{'Dataset':<25} {'Model':<12} {'NDCG@10':<12} {'MRR@10':<12} {'Recall@10':<12} {'Gap':<12}")
    print("-" * 100)

    for ret_r, rer_r in zip(retriever_results, reranker_results):
        # Student (retriever) row
        print(f"{ret_r.dataset:<25} {'Student':<12} {ret_r.ndcg_at_10:<12.4f} {ret_r.mrr_at_10:<12.4f} {ret_r.recall_at_10:<12.4f} {'-':<12}")
        # Teacher (reranker) row with gap
        ndcg_gap = rer_r.ndcg_at_10 - ret_r.ndcg_at_10
        print(f"{'':<25} {'Teacher':<12} {rer_r.ndcg_at_10:<12.4f} {rer_r.mrr_at_10:<12.4f} {rer_r.recall_at_10:<12.4f} {ndcg_gap:+.4f}")
        print("-" * 100)

    # Averages
    if retriever_results and reranker_results:
        avg_ret_ndcg = sum(r.ndcg_at_10 for r in retriever_results) / len(retriever_results)
        avg_ret_mrr = sum(r.mrr_at_10 for r in retriever_results) / len(retriever_results)
        avg_ret_recall = sum(r.recall_at_10 for r in retriever_results) / len(retriever_results)

        avg_rer_ndcg = sum(r.ndcg_at_10 for r in reranker_results) / len(reranker_results)
        avg_rer_mrr = sum(r.mrr_at_10 for r in reranker_results) / len(reranker_results)
        avg_rer_recall = sum(r.recall_at_10 for r in reranker_results) / len(reranker_results)

        avg_gap = avg_rer_ndcg - avg_ret_ndcg

        print(f"{'AVERAGE':<25} {'Student':<12} {avg_ret_ndcg:<12.4f} {avg_ret_mrr:<12.4f} {avg_ret_recall:<12.4f} {'-':<12}")
        print(f"{'':<25} {'Teacher':<12} {avg_rer_ndcg:<12.4f} {avg_rer_mrr:<12.4f} {avg_rer_recall:<12.4f} {avg_gap:+.4f}")

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retriever and reranker models on IR datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--retriever-model",
        type=str,
        default="BAAI/bge-m3",
        help="Retriever model path (default: BAAI/bge-m3)"
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="gemma2",
        choices=["minicpm", "gemma2"],
        help="Reranker model name (default: gemma2)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing prepared evaluation datasets"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Datasets to evaluate on"
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=100,
        help="Number of documents to retrieve (default: 100)"
    )
    parser.add_argument(
        "--rerank-top-k",
        type=int,
        default=100,
        help="Number of documents to rerank (default: 100)"
    )
    parser.add_argument(
        "--retriever-batch-size",
        type=int,
        default=64,
        help="Batch size for retriever encoding (default: 64)"
    )
    parser.add_argument(
        "--reranker-batch-size",
        type=int,
        default=32,
        help="Batch size for reranker inference (default: 32)"
    )
    parser.add_argument(
        "--quantize",
        type=str,
        default="none",
        choices=["none", "int8", "int4"],
        help="Reranker quantization mode (default: none)"
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="Maximum sequence length for retriever (default: 4096)"
    )
    parser.add_argument(
        "--reranker-max-length",
        type=int,
        default=1024,
        help="Maximum input length for reranker (default: 1024)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file for results (optional)"
    )
    parser.add_argument(
        "--skip-reranker",
        action="store_true",
        help="Skip reranker evaluation (only evaluate retriever)"
    )

    args = parser.parse_args()

    # Check data directory
    if not args.data_dir.exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        sys.exit(1)

    # Load retriever
    retriever = DenseRetriever(args.retriever_model, max_seq_length=args.max_seq_length)

    # Load reranker (if needed)
    reranker = None
    if not args.skip_reranker:
        reranker = Reranker(
            model_name=args.reranker_model,
            quantize=args.quantize,
            max_length=args.reranker_max_length,
        )

    # Evaluate on each dataset
    retriever_results = []
    reranker_results = []

    for dataset_name in args.datasets:
        try:
            # Load data
            queries, corpus, qrels = load_eval_data(args.data_dir, dataset_name)

            # Filter queries that have qrels
            queries = {qid: q for qid, q in queries.items() if qid in qrels}
            if not queries:
                print(f"Warning: No queries with relevance judgments for {dataset_name}")
                continue

            print(f"\nDataset: {dataset_name}")
            print(f"  Queries: {len(queries)}, Corpus: {len(corpus)} documents")

            # Evaluate retriever
            ret_result, retrieval_results = evaluate_retrieval_only(
                retriever=retriever,
                queries=queries,
                corpus=corpus,
                qrels=qrels,
                dataset_name=dataset_name,
                top_k=args.retrieval_top_k,
                batch_size=args.retriever_batch_size,
            )
            retriever_results.append(ret_result)

            # Evaluate reranker
            if reranker is not None:
                rer_result = evaluate_with_reranker(
                    reranker=reranker,
                    retrieval_results=retrieval_results,
                    queries=queries,
                    corpus=corpus,
                    qrels=qrels,
                    dataset_name=dataset_name,
                    rerank_top_k=args.rerank_top_k,
                    batch_size=args.reranker_batch_size,
                )
                reranker_results.append(rer_result)

        except Exception as e:
            print(f"Error evaluating {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    # Print comparison
    if retriever_results:
        if reranker_results:
            print_comparison(retriever_results, reranker_results)
        else:
            print("\n" + "=" * 82)
            print("RETRIEVER RESULTS")
            print("=" * 82)
            print(f"\n{'Dataset':<20} {'NDCG@10':<12} {'MRR@10':<12} {'Recall@10':<12}")
            print("-" * 82)
            for r in retriever_results:
                print(f"{r.dataset:<20} {r.ndcg_at_10:<12.4f} {r.mrr_at_10:<12.4f} {r.recall_at_10:<12.4f}")

    # Save results
    if args.output and retriever_results:
        output_data = {
            "retriever_model": args.retriever_model,
            "reranker_model": args.reranker_model if reranker else None,
            "datasets": {}
        }
        for ret_r in retriever_results:
            output_data["datasets"][ret_r.dataset] = {
                "retriever": {
                    "ndcg@10": ret_r.ndcg_at_10,
                    "mrr@10": ret_r.mrr_at_10,
                    "recall@10": ret_r.recall_at_10,
                    "num_queries": ret_r.num_queries,
                    "num_corpus": ret_r.num_corpus,
                }
            }

        for rer_r in reranker_results:
            if rer_r.dataset in output_data["datasets"]:
                output_data["datasets"][rer_r.dataset]["reranker"] = {
                    "ndcg@10": rer_r.ndcg_at_10,
                    "mrr@10": rer_r.mrr_at_10,
                    "recall@10": rer_r.recall_at_10,
                }
                # Compute gap
                ret_ndcg = output_data["datasets"][rer_r.dataset]["retriever"]["ndcg@10"]
                output_data["datasets"][rer_r.dataset]["gap"] = {
                    "ndcg@10": rer_r.ndcg_at_10 - ret_ndcg,
                }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
