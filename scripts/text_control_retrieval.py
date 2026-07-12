import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
OUT_DIR = ROOT / "data" / "results" / "text_control"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_split(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def build_documents(records: dict, field: str) -> tuple[list[str], list[str]]:
    video_ids = sorted(records)
    docs = []
    for video_id in video_ids:
        captions = records[video_id].get(field, []) or []
        docs.append(" ".join(normalize(caption) for caption in captions))
    return video_ids, docs


def build_queries(records: dict, field: str) -> list[dict]:
    queries = []
    for video_id in sorted(records):
        for idx, caption in enumerate(records[video_id].get(field, []) or []):
            queries.append(
                {
                    "video_id": video_id,
                    "caption_index": idx,
                    "caption": normalize(caption),
                }
            )
    return queries


def rank_targets(similarities: np.ndarray, query_targets: list[str], doc_ids: list[str]) -> list[int]:
    ranks = []
    id_to_col = {video_id: idx for idx, video_id in enumerate(doc_ids)}
    for row_idx, target_id in enumerate(query_targets):
        order = np.argsort(-similarities[row_idx])
        target_col = id_to_col[target_id]
        rank = int(np.where(order == target_col)[0][0]) + 1
        ranks.append(rank)
    return ranks


def bootstrap_interval(values: list[float], seed: int = 7, samples: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = []
    for _ in range(samples):
        idx = rng.integers(0, len(arr), len(arr))
        means.append(float(arr[idx].mean()))
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def summarize(split: str, source_field: str, target_field: str, ranks: list[int]) -> dict:
    n = len(ranks)
    r1_values = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5_values = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr_values = [1.0 / rank for rank in ranks]
    r1_low, r1_high = bootstrap_interval(r1_values)
    r5_low, r5_high = bootstrap_interval(r5_values)
    mrr_low, mrr_high = bootstrap_interval(mrr_values)
    return {
        "split": split,
        "source_caption_type": source_field,
        "target_caption_type": target_field,
        "queries": n,
        "recall_at_1": sum(r1_values) / n,
        "recall_at_1_ci_low": r1_low,
        "recall_at_1_ci_high": r1_high,
        "recall_at_5": sum(r5_values) / n,
        "recall_at_5_ci_low": r5_low,
        "recall_at_5_ci_high": r5_high,
        "mrr": sum(mrr_values) / n,
        "mrr_ci_low": mrr_low,
        "mrr_ci_high": mrr_high,
        "median_rank": statistics.median(ranks),
        "mean_rank": statistics.mean(ranks),
    }


def evaluate_split(split: str) -> list[dict]:
    records = load_split(split)
    corpus_by_field = {}
    docs_by_field = {}
    ids_by_field = {}
    queries_by_field = {}

    all_text = []
    for field in CAPTION_FIELDS:
        video_ids, docs = build_documents(records, field)
        queries = build_queries(records, field)
        ids_by_field[field] = video_ids
        docs_by_field[field] = docs
        queries_by_field[field] = queries
        all_text.extend(docs)
        all_text.extend(query["caption"] for query in queries)

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
    vectorizer.fit(all_text)

    for field in CAPTION_FIELDS:
        corpus_by_field[field] = vectorizer.transform(docs_by_field[field])

    rows = []
    detailed_rows = []
    for source_field in CAPTION_FIELDS:
        queries = queries_by_field[source_field]
        query_matrix = vectorizer.transform([query["caption"] for query in queries])
        query_targets = [query["video_id"] for query in queries]

        for target_field in CAPTION_FIELDS:
            sim = cosine_similarity(query_matrix, corpus_by_field[target_field])
            ranks = rank_targets(sim, query_targets, ids_by_field[target_field])
            rows.append(summarize(split, source_field, target_field, ranks))

            for query, rank in zip(queries, ranks):
                detailed_rows.append(
                    {
                        "split": split,
                        "source_caption_type": source_field,
                        "target_caption_type": target_field,
                        "video_id": query["video_id"],
                        "caption_index": query["caption_index"],
                        "rank": rank,
                    }
                )

    detail_path = OUT_DIR / f"{split}_text_control_ranks.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_rows)

    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for split in ["val", "test"]:
        all_rows.extend(evaluate_split(split))

    metrics_path = OUT_DIR / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wrote {metrics_path} ({len(all_rows)} metric rows)")


if __name__ == "__main__":
    main()
