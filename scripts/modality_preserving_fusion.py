import csv
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

from modality_calibrated_rerank import (
    CAPTION_FIELDS,
    DATA_DIR,
    MAX_SECONDS,
    OUT_DIR as CALIBRATED_OUT_DIR,
    RRF_K,
    TARGET_RATE,
    VIDEO_DIR,
    bootstrap_interval,
    collect_queries,
    dense_ranks,
    encode_clap_audios,
    encode_clap_texts,
    encode_clip_images,
    encode_clip_texts,
    load_records,
    rank_targets,
    row_zscore,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "results" / "modality_preserving_fusion"


def score_formula(name: str, clip_sim: np.ndarray, clap_sim: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    base = alpha * clip_sim + (1.0 - alpha) * clap_sim
    if name == "linear":
        return base
    if name == "min_agreement":
        return base + beta * np.minimum(clip_sim, clap_sim)
    if name == "disagreement_penalty":
        return base - beta * np.abs(clip_sim - clap_sim)
    if name == "audio_contrast":
        return base + beta * (clap_sim - clip_sim)
    if name == "rrf":
        clip_rank = dense_ranks(clip_sim)
        clap_rank = dense_ranks(clap_sim)
        return alpha / (RRF_K + clip_rank) + (1.0 - alpha) / (RRF_K + clap_rank)
    if name == "clap_gate":
        clap_rank = dense_ranks(clap_sim)
        return np.where(clap_rank <= beta, base, -1.0e9)
    if name == "clip_gate":
        clip_rank = dense_ranks(clip_sim)
        return np.where(clip_rank <= beta, base, -1.0e9)
    if name == "union_gate":
        clip_rank = dense_ranks(clip_sim)
        clap_rank = dense_ranks(clap_sim)
        return np.where((clip_rank <= beta) | (clap_rank <= beta), base, -1.0e9)
    if name == "intersection_gate":
        clip_rank = dense_ranks(clip_sim)
        clap_rank = dense_ranks(clap_sim)
        return np.where((clip_rank <= beta) & (clap_rank <= beta), base, -1.0e9)
    raise ValueError(name)


def metric_tuple(ranks: list[int]) -> tuple[float, float, float]:
    r1 = sum(rank <= 1 for rank in ranks) / len(ranks)
    r5 = sum(rank <= 5 for rank in ranks) / len(ranks)
    mrr = sum(1.0 / rank for rank in ranks) / len(ranks)
    return r1, r5, mrr


def summarize(split: str, caption_type: str, condition: str, params: dict, ranks: list[int], top1: list[int], original_top1: list[int], candidate_count: int) -> dict:
    r1_values = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5_values = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr_values = [1.0 / rank for rank in ranks]
    invariant = [1.0 if a == b else 0.0 for a, b in zip(top1, original_top1)]
    r1_low, r1_high = bootstrap_interval(r1_values)
    inv_low, inv_high = bootstrap_interval(invariant)
    return {
        "split": split,
        "caption_type": caption_type,
        "condition": condition,
        "formula": params["formula"],
        "alpha_clip": params["alpha"],
        "beta": params["beta"],
        "queries": len(ranks),
        "candidate_videos": candidate_count,
        "recall_at_1": sum(r1_values) / len(r1_values),
        "recall_at_1_ci_low": r1_low,
        "recall_at_1_ci_high": r1_high,
        "recall_at_5": sum(r5_values) / len(r5_values),
        "mrr": sum(mrr_values) / len(mrr_values),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "top1_invariance": sum(invariant) / len(invariant),
        "top1_invariance_ci_low": inv_low,
        "top1_invariance_ci_high": inv_high,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    _ = DATA_DIR, VIDEO_DIR, TARGET_RATE, MAX_SECONDS, CALIBRATED_OUT_DIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
    clip_model.eval()

    clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused", use_safetensors=True).to(device)
    clap_model.eval()

    split_cache = {}
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = sorted(records)
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        split_cache[split] = {
            "records": records,
            "video_ids": video_ids,
            "id_to_idx": {video_id: idx for idx, video_id in enumerate(video_ids)},
            "clip_image": encode_clip_images(clip_model, clip_processor, device, paths).numpy(),
            "clap_audio": encode_clap_audios(clap_model, clap_processor, device, paths).numpy(),
        }

    sim_cache = {}
    for split, cache in split_cache.items():
        sim_cache[split] = {}
        for caption_type in CAPTION_FIELDS:
            queries, targets, metadata = collect_queries(cache["records"], cache["video_ids"], caption_type, cache["id_to_idx"])
            clip_text = encode_clip_texts(clip_model, clip_processor, device, queries).numpy()
            clap_text = encode_clap_texts(clap_model, clap_processor, device, queries).numpy()
            sim_cache[split][caption_type] = {
                "clip": row_zscore(clip_text @ cache["clip_image"].T),
                "clap": row_zscore(clap_text @ cache["clap_audio"].T),
                "targets": targets,
                "metadata": metadata,
            }

    formulas = [
        "linear",
        "min_agreement",
        "disagreement_penalty",
        "audio_contrast",
        "rrf",
        "clap_gate",
        "clip_gate",
        "union_gate",
        "intersection_gate",
    ]
    alpha_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    beta_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 11)]
    gate_grid = [5, 10, 20, 50, 100, 150, 200]

    selected = []
    metrics = []
    rank_rows = []

    for caption_type in CAPTION_FIELDS:
        val_sims = sim_cache["val"][caption_type]
        best = None
        candidate_rows = []
        for formula in formulas:
            for alpha in alpha_grid:
                if formula in {"linear", "rrf"}:
                    betas = [0.0]
                elif formula.endswith("_gate"):
                    betas = gate_grid
                else:
                    betas = beta_grid
                for beta in betas:
                    scores = score_formula(formula, val_sims["clip"], val_sims["clap"], alpha, beta)
                    ranks, _ = rank_targets(scores, val_sims["targets"])
                    r1, r5, mrr = metric_tuple(ranks)
                    row = {
                        "caption_type": caption_type,
                        "formula": formula,
                        "alpha": alpha,
                        "beta": beta,
                        "val_recall_at_1": r1,
                        "val_recall_at_5": r5,
                        "val_mrr": mrr,
                    }
                    candidate_rows.append(row)
                    key = (r1, r5, mrr, -abs(alpha - 0.5), -beta)
                    if best is None or key > best["key"]:
                        best = {"key": key, **row}
        params = {"formula": best["formula"], "alpha": float(best["alpha"]), "beta": float(best["beta"])}
        selected.append({k: v for k, v in best.items() if k != "key"})

        for split in ["val", "test"]:
            cache = split_cache[split]
            sims = sim_cache[split][caption_type]
            perm = np.roll(np.arange(len(cache["video_ids"])), 1)
            conditions = {
                "original": (sims["clip"], sims["clap"]),
                "audio_swapped": (sims["clip"], sims["clap"][:, perm]),
                "visual_swapped": (sims["clip"][:, perm], sims["clap"]),
            }
            original_scores = score_formula(params["formula"], sims["clip"], sims["clap"], params["alpha"], params["beta"])
            original_ranks, original_top1 = rank_targets(original_scores, sims["targets"])
            for condition, (condition_clip, condition_clap) in conditions.items():
                if condition == "original":
                    scores = original_scores
                    ranks, top1 = original_ranks, original_top1
                else:
                    scores = score_formula(params["formula"], condition_clip, condition_clap, params["alpha"], params["beta"])
                    ranks, top1 = rank_targets(scores, sims["targets"])
                metrics.append(
                    summarize(split, caption_type, condition, params, ranks, top1, original_top1, len(cache["video_ids"]))
                )
                for query_idx, rank in enumerate(ranks):
                    rank_rows.append(
                        {
                            "split": split,
                            "caption_type": caption_type,
                            "condition": condition,
                            "video_id": sims["metadata"][query_idx]["video_id"],
                            "caption_index": sims["metadata"][query_idx]["caption_index"],
                            "rank": rank,
                            "top1_video_id": cache["video_ids"][top1[query_idx]],
                            "target_score": float(scores[query_idx, sims["targets"][query_idx]]),
                            "top1_score": float(scores[query_idx, top1[query_idx]]),
                        }
                    )
        write_csv(OUT_DIR / f"val_grid_{caption_type}.csv", candidate_rows)

    write_csv(OUT_DIR / "selected_params.csv", selected)
    write_csv(OUT_DIR / "metrics.csv", metrics)
    write_csv(OUT_DIR / "ranks.csv", rank_rows)

    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    md = ["# Modality-Preserving Fusion\n"]
    md.append("Validation-selected formula family over frozen CLIP/CLAP score matrices. Selection maximizes validation R@1, then R@5 and MRR.\n")
    md.append("## Selected Parameters\n")
    md.append("| Query factor | Formula | Alpha | Beta | Val R@1 | Val R@5 | Val MRR |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in selected:
        md.append(
            f"| {label[row['caption_type']]} | {row['formula']} | {row['alpha']:.2f} | {row['beta']:.2f} | "
            f"{fmt(row['val_recall_at_1'])} | {fmt(row['val_recall_at_5'])} | {fmt(row['val_mrr'])} |"
        )
    md.append("\n## Test Split\n")
    md.append("| Query factor | Condition | R@1 | R@5 | MRR | Median rank | Top-1 invariance |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in metrics:
        if row["split"] != "test":
            continue
        md.append(
            f"| {label[row['caption_type']]} | {row['condition']} | {fmt(row['recall_at_1'])} | "
            f"{fmt(row['recall_at_5'])} | {fmt(row['mrr'])} | {row['median_rank']:.0f} | {fmt(row['top1_invariance'])} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"device={device}")
    print(f"Wrote {OUT_DIR / 'selected_params.csv'}")
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
