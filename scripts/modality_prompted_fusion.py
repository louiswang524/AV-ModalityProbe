import csv
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

from modality_calibrated_rerank import (
    CAPTION_FIELDS,
    VIDEO_DIR,
    bootstrap_interval,
    collect_queries,
    encode_clap_audios,
    encode_clap_texts,
    encode_clip_images,
    encode_clip_texts,
    l2_normalize,
    load_records,
    rank_targets,
    row_zscore,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "results" / "modality_prompted_fusion"

CLIP_TEMPLATES = {
    "audio_captions": ["{}"],
    "visual_captions": ["{}", "a photo of {}", "a video frame of {}", "a scene showing {}"],
    "audio_visual_captions": ["{}", "a video frame of {}", "a scene showing {}"],
    "GPT_AV_captions": ["{}", "a video frame of {}", "a scene showing {}"],
}

CLAP_TEMPLATES = {
    "audio_captions": ["{}", "the sound of {}", "audio of {}", "a recording of {}"],
    "visual_captions": ["{}"],
    "audio_visual_captions": ["{}", "the sound of {}", "audio of {}", "a video with the sound of {}"],
    "GPT_AV_captions": ["{}", "the sound of {}", "audio of {}", "a video with the sound of {}"],
}


def prompted_text_features(encoder, model, processor, device, queries: list[str], templates: list[str]) -> np.ndarray:
    variants = [[template.format(query) for template in templates] for query in queries]
    flat = [text for group in variants for text in group]
    feats = encoder(model, processor, device, flat).reshape(len(queries), len(templates), -1)
    feats = l2_normalize(feats.mean(dim=1))
    return feats.numpy()


def metric_tuple(ranks: list[int]) -> tuple[float, float, float]:
    r1 = sum(rank <= 1 for rank in ranks) / len(ranks)
    r5 = sum(rank <= 5 for rank in ranks) / len(ranks)
    mrr = sum(1.0 / rank for rank in ranks) / len(ranks)
    return r1, r5, mrr


def summarize(split: str, caption_type: str, condition: str, alpha: float, ranks: list[int], top1: list[int], original_top1: list[int], candidate_count: int) -> dict:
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
        "alpha_clip": alpha,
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
            clip_text = prompted_text_features(
                encode_clip_texts,
                clip_model,
                clip_processor,
                device,
                queries,
                CLIP_TEMPLATES[caption_type],
            )
            clap_text = prompted_text_features(
                encode_clap_texts,
                clap_model,
                clap_processor,
                device,
                queries,
                CLAP_TEMPLATES[caption_type],
            )
            sim_cache[split][caption_type] = {
                "clip": row_zscore(clip_text @ cache["clip_image"].T),
                "clap": row_zscore(clap_text @ cache["clap_audio"].T),
                "targets": targets,
                "metadata": metadata,
            }

    alpha_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    selected = []
    metrics = []
    rank_rows = []

    for caption_type in CAPTION_FIELDS:
        val_sims = sim_cache["val"][caption_type]
        best = None
        for alpha in alpha_grid:
            scores = alpha * val_sims["clip"] + (1.0 - alpha) * val_sims["clap"]
            ranks, _ = rank_targets(scores, val_sims["targets"])
            r1, r5, mrr = metric_tuple(ranks)
            key = (r1, r5, mrr, -abs(alpha - 0.5))
            if best is None or key > best["key"]:
                best = {
                    "key": key,
                    "caption_type": caption_type,
                    "alpha_clip": alpha,
                    "val_recall_at_1": r1,
                    "val_recall_at_5": r5,
                    "val_mrr": mrr,
                }
        selected.append({k: v for k, v in best.items() if k != "key"})
        alpha = float(best["alpha_clip"])

        for split in ["val", "test"]:
            cache = split_cache[split]
            sims = sim_cache[split][caption_type]
            perm = np.roll(np.arange(len(cache["video_ids"])), 1)
            conditions = {
                "original": (sims["clip"], sims["clap"]),
                "audio_swapped": (sims["clip"], sims["clap"][:, perm]),
                "visual_swapped": (sims["clip"][:, perm], sims["clap"]),
            }
            original_scores = alpha * sims["clip"] + (1.0 - alpha) * sims["clap"]
            original_ranks, original_top1 = rank_targets(original_scores, sims["targets"])
            for condition, (condition_clip, condition_clap) in conditions.items():
                if condition == "original":
                    scores = original_scores
                    ranks, top1 = original_ranks, original_top1
                else:
                    scores = alpha * condition_clip + (1.0 - alpha) * condition_clap
                    ranks, top1 = rank_targets(scores, sims["targets"])
                metrics.append(summarize(split, caption_type, condition, alpha, ranks, top1, original_top1, len(cache["video_ids"])))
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

    write_csv(OUT_DIR / "selected_params.csv", selected)
    write_csv(OUT_DIR / "metrics.csv", metrics)
    write_csv(OUT_DIR / "ranks.csv", rank_rows)

    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    md = ["# Modality-Prompted Fusion\n"]
    md.append("Prompt-ensembled CLIP and CLAP text encodings with validation-selected fusion weights.\n")
    md.append("## Selected Parameters\n")
    md.append("| Query factor | Alpha | Val R@1 | Val R@5 | Val MRR |")
    md.append("| --- | ---: | ---: | ---: | ---: |")
    for row in selected:
        md.append(
            f"| {label[row['caption_type']]} | {row['alpha_clip']:.2f} | "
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
