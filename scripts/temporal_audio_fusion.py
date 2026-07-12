import csv
import json
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
OUT_DIR = ROOT / "data" / "results" / "temporal_audio_fusion"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

TARGET_RATE = 48_000
WINDOW_SECONDS = 10
STRIDE_SECONDS = 5
ALPHAS = [round(float(x), 2) for x in np.linspace(0.0, 1.0, 21)]


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def load_first_frame(path: Path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            return frame.to_image().convert("RGB")
    raise RuntimeError(f"No frame decoded: {path}")


def load_full_audio(path: Path) -> np.ndarray:
    samples = []
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream: {path}")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_RATE)
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                samples.append(out_frame.to_ndarray().reshape(-1).astype("float32"))
    if not samples:
        raise RuntimeError(f"No audio decoded: {path}")
    return np.concatenate(samples)


def split_audio(audio: np.ndarray) -> list[np.ndarray]:
    window = TARGET_RATE * WINDOW_SECONDS
    stride = TARGET_RATE * STRIDE_SECONDS
    segments = []
    if len(audio) <= window:
        return [audio]
    starts = list(range(0, max(1, len(audio) - window + 1), stride))
    last_start = max(0, len(audio) - window)
    if starts[-1] != last_start:
        starts.append(last_start)
    for start in starts:
        segments.append(audio[start : start + window])
    return segments


def encode_clip_images(model, processor, device, paths: list[Path], batch_size: int = 32) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        images = [load_first_frame(path) for path in paths[start : start + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_clap_segments(model, processor, device, paths: list[Path], batch_size: int = 16) -> tuple[torch.Tensor, np.ndarray, list[int]]:
    all_segments = []
    segment_to_video = []
    segment_counts = []
    for video_idx, path in enumerate(paths):
        segments = split_audio(load_full_audio(path))
        segment_counts.append(len(segments))
        all_segments.extend(segments)
        segment_to_video.extend([video_idx] * len(segments))

    batches = []
    for start in range(0, len(all_segments), batch_size):
        audios = all_segments[start : start + batch_size]
        inputs = processor(audio=audios, sampling_rate=TARGET_RATE, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            feats = model.get_audio_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0), np.asarray(segment_to_video, dtype=np.int32), segment_counts


def encode_clip_texts(model, processor, device, texts: list[str], batch_size: int = 64) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_clap_texts(model, processor, device, texts: list[str], batch_size: int = 64) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def row_zscore(sim: np.ndarray) -> np.ndarray:
    mean = sim.mean(axis=1, keepdims=True)
    std = sim.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    return (sim - mean) / std


def aggregate_segments(segment_sim: np.ndarray, segment_to_video: np.ndarray, video_count: int, method: str) -> np.ndarray:
    out = np.empty((segment_sim.shape[0], video_count), dtype=np.float32)
    groups = [np.where(segment_to_video == idx)[0] for idx in range(video_count)]
    for video_idx, seg_idx in enumerate(groups):
        values = segment_sim[:, seg_idx]
        if method == "first":
            out[:, video_idx] = values[:, 0]
        elif method == "max":
            out[:, video_idx] = values.max(axis=1)
        elif method == "mean":
            out[:, video_idx] = values.mean(axis=1)
        elif method == "top2_mean":
            k = min(2, values.shape[1])
            out[:, video_idx] = np.partition(values, -k, axis=1)[:, -k:].mean(axis=1)
        elif method == "top3_mean":
            k = min(3, values.shape[1])
            out[:, video_idx] = np.partition(values, -k, axis=1)[:, -k:].mean(axis=1)
        elif method == "softmax_0.05":
            out[:, video_idx] = softmax_pool(values, 0.05)
        elif method == "softmax_0.10":
            out[:, video_idx] = softmax_pool(values, 0.10)
        else:
            raise ValueError(method)
    return out


def softmax_pool(values: np.ndarray, tau: float) -> np.ndarray:
    vmax = values.max(axis=1, keepdims=True)
    weights = np.exp((values - vmax) / tau)
    weights = weights / weights.sum(axis=1, keepdims=True)
    return (weights * values).sum(axis=1)


def rank_targets(similarities: np.ndarray, target_indices: list[int]) -> tuple[list[int], list[int]]:
    ranks = []
    top1 = []
    for row_idx, target_idx in enumerate(target_indices):
        order = np.argsort(-similarities[row_idx])
        top1.append(int(order[0]))
        ranks.append(int(np.where(order == target_idx)[0][0]) + 1)
    return ranks, top1


def bootstrap_interval(values: list[float], seed: int = 7, samples: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = []
    for _ in range(samples):
        idx = rng.integers(0, len(arr), len(arr))
        means.append(float(arr[idx].mean()))
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def summarize(split: str, caption_type: str, model: str, condition: str, ranks: list[int], top1: list[int], original_top1: list[int], candidate_count: int, alpha: float | None = None, aggregation: str | None = None) -> dict:
    r1 = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5 = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr = [1.0 / rank for rank in ranks]
    invariant = [1.0 if a == b else 0.0 for a, b in zip(top1, original_top1)]
    r1_low, r1_high = bootstrap_interval(r1)
    return {
        "split": split,
        "caption_type": caption_type,
        "model": model,
        "condition": condition,
        "aggregation": aggregation or "",
        "alpha_clip": "" if alpha is None else alpha,
        "queries": len(ranks),
        "candidate_videos": candidate_count,
        "recall_at_1": sum(r1) / len(r1),
        "recall_at_1_ci_low": r1_low,
        "recall_at_1_ci_high": r1_high,
        "recall_at_5": sum(r5) / len(r5),
        "mrr": sum(mrr) / len(mrr),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "top1_invariance": sum(invariant) / len(invariant),
    }


def collect_queries(records: dict, video_ids: list[str], caption_type: str, id_to_idx: dict[str, int]) -> tuple[list[str], list[int], list[dict]]:
    queries = []
    targets = []
    metadata = []
    for video_id in video_ids:
        for caption_index, caption in enumerate(records[video_id].get(caption_type, []) or []):
            queries.append(normalize(caption))
            targets.append(id_to_idx[video_id])
            metadata.append({"video_id": video_id, "caption_index": caption_index})
    return queries, targets, metadata


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def metric_key(ranks: list[int]) -> tuple[float, float, float]:
    return (
        sum(rank <= 1 for rank in ranks) / len(ranks),
        sum(rank <= 5 for rank in ranks) / len(ranks),
        sum(1.0 / rank for rank in ranks) / len(ranks),
    )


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

    aggregations = ["first", "max", "mean", "top2_mean", "top3_mean", "softmax_0.05", "softmax_0.10"]
    split_cache = {}
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = sorted(records)
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        clip_image = encode_clip_images(clip_model, clip_processor, device, paths).numpy()
        clap_segments, segment_to_video, segment_counts = encode_clap_segments(clap_model, clap_processor, device, paths)
        split_cache[split] = {
            "records": records,
            "video_ids": video_ids,
            "id_to_idx": {video_id: idx for idx, video_id in enumerate(video_ids)},
            "clip_image": clip_image,
            "clap_segments": clap_segments.numpy(),
            "segment_to_video": segment_to_video,
            "segment_counts": segment_counts,
        }

    selection_rows = []
    metrics = []
    rank_rows = []

    sim_cache = defaultdict(dict)
    for split in ["val", "test"]:
        cache = split_cache[split]
        for caption_type in CAPTION_FIELDS:
            queries, targets, metadata = collect_queries(cache["records"], cache["video_ids"], caption_type, cache["id_to_idx"])
            clip_text = encode_clip_texts(clip_model, clip_processor, device, queries).numpy()
            clap_text = encode_clap_texts(clap_model, clap_processor, device, queries).numpy()
            segment_sim = clap_text @ cache["clap_segments"].T
            audio_sims = {
                agg: aggregate_segments(segment_sim, cache["segment_to_video"], len(cache["video_ids"]), agg)
                for agg in aggregations
            }
            sim_cache[split][caption_type] = {
                "targets": targets,
                "metadata": metadata,
                "clip_sim": row_zscore(clip_text @ cache["clip_image"].T),
                "audio_sims": audio_sims,
            }

            for agg, sim in audio_sims.items():
                ranks, top1 = rank_targets(sim, targets)
                metrics.append(
                    summarize(split, caption_type, "temporal_clap", "original", ranks, top1, top1, len(cache["video_ids"]), aggregation=agg)
                )

    for caption_type in CAPTION_FIELDS:
        val = sim_cache["val"][caption_type]
        best = None
        for agg in aggregations:
            audio_z = row_zscore(val["audio_sims"][agg])
            for alpha in ALPHAS:
                fused = alpha * val["clip_sim"] + (1.0 - alpha) * audio_z
                ranks, _ = rank_targets(fused, val["targets"])
                key = (*metric_key(ranks), -abs(alpha - 0.5))
                if best is None or key > best["key"]:
                    best = {"key": key, "caption_type": caption_type, "aggregation": agg, "alpha_clip": alpha}

        params = {k: v for k, v in best.items() if k != "key"}
        selection_rows.append(params)

        for split in ["val", "test"]:
            cache = split_cache[split]
            sims = sim_cache[split][caption_type]
            audio_z = row_zscore(sims["audio_sims"][params["aggregation"]])
            clip_sim = sims["clip_sim"]
            perm = np.roll(np.arange(len(cache["video_ids"])), 1)
            conditions = {
                "original": (clip_sim, audio_z),
                "audio_swapped": (clip_sim, audio_z[:, perm]),
                "visual_swapped": (clip_sim[:, perm], audio_z),
            }
            original = params["alpha_clip"] * clip_sim + (1.0 - params["alpha_clip"]) * audio_z
            original_ranks, original_top1 = rank_targets(original, sims["targets"])
            for condition, (condition_clip, condition_audio) in conditions.items():
                if condition == "original":
                    scores = original
                    ranks, top1 = original_ranks, original_top1
                else:
                    scores = params["alpha_clip"] * condition_clip + (1.0 - params["alpha_clip"]) * condition_audio
                    ranks, top1 = rank_targets(scores, sims["targets"])
                metrics.append(
                    summarize(
                        split,
                        caption_type,
                        "temporal_fusion",
                        condition,
                        ranks,
                        top1,
                        original_top1,
                        len(cache["video_ids"]),
                        alpha=params["alpha_clip"],
                        aggregation=params["aggregation"],
                    )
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

    write_csv(OUT_DIR / "metrics.csv", metrics)
    write_csv(OUT_DIR / "ranks.csv", rank_rows)
    write_csv(OUT_DIR / "selected_params.csv", selection_rows)

    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    md = ["# Temporal Audio Fusion\n"]
    md.append(
        f"CLAP audio is encoded over {WINDOW_SECONDS}s windows with {STRIDE_SECONDS}s stride; candidate scores aggregate segment evidence before retrieval.\n"
    )
    md.append("## Segment Counts\n")
    for split in ["val", "test"]:
        counts = split_cache[split]["segment_counts"]
        md.append(
            f"- {split}: {sum(counts)} segments over {len(counts)} videos; median {np.median(counts):.0f}, max {max(counts)} segments/video."
        )
    md.append("\n## Selected Fusion Parameters\n")
    md.append("| Query factor | Aggregation | Alpha |")
    md.append("| --- | --- | ---: |")
    for row in selection_rows:
        md.append(f"| {label[row['caption_type']]} | {row['aggregation']} | {row['alpha_clip']:.2f} |")
    md.append("\n## Test Split: Selected Temporal Fusion\n")
    md.append("| Query factor | Condition | R@1 | R@5 | MRR | Median rank | Top-1 invariance |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in metrics:
        if row["split"] == "test" and row["model"] == "temporal_fusion":
            md.append(
                f"| {label[row['caption_type']]} | {row['condition']} | {fmt(float(row['recall_at_1']))} | "
                f"{fmt(float(row['recall_at_5']))} | {fmt(float(row['mrr']))} | {float(row['median_rank']):.0f} | {fmt(float(row['top1_invariance']))} |"
            )
    md.append("\n## Test Split: Temporal CLAP Only\n")
    md.append("| Query factor | Aggregation | R@1 | R@5 | MRR | Median rank |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in metrics:
        if row["split"] == "test" and row["model"] == "temporal_clap":
            md.append(
                f"| {label[row['caption_type']]} | {row['aggregation']} | {fmt(float(row['recall_at_1']))} | "
                f"{fmt(float(row['recall_at_5']))} | {fmt(float(row['mrr']))} | {float(row['median_rank']):.0f} |"
            )
    (OUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"device={device}")
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'ranks.csv'}")
    print(f"Wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
