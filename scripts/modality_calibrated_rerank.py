import csv
import json
from pathlib import Path

import av
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
OUT_DIR = ROOT / "data" / "results" / "modality_calibrated_rerank"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

TARGET_RATE = 48_000
MAX_SECONDS = 10
RRF_K = 60.0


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


def load_audio(path: Path) -> np.ndarray:
    samples = []
    total = 0
    max_samples = TARGET_RATE * MAX_SECONDS
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream: {path}")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_RATE)
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray().reshape(-1).astype("float32")
                samples.append(arr)
                total += len(arr)
                if total >= max_samples:
                    break
            if total >= max_samples:
                break
    if not samples:
        raise RuntimeError(f"No audio decoded: {path}")
    return np.concatenate(samples)[:max_samples]


def encode_clip_images(model, processor, device, paths: list[Path], batch_size: int = 32) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        images = [load_first_frame(path) for path in paths[start : start + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_clap_audios(model, processor, device, paths: list[Path], batch_size: int = 8) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        audios = [load_audio(path) for path in paths[start : start + batch_size]]
        inputs = processor(audio=audios, sampling_rate=TARGET_RATE, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            feats = model.get_audio_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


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


def dense_ranks(sim: np.ndarray) -> np.ndarray:
    order = np.argsort(-sim, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    positions = np.arange(1, sim.shape[1] + 1, dtype=np.float32)
    ranks[np.arange(sim.shape[0])[:, None], order] = positions
    return ranks


def margins(sim: np.ndarray) -> np.ndarray:
    top2 = np.partition(sim, -2, axis=1)[:, -2:]
    top2.sort(axis=1)
    return (top2[:, 1] - top2[:, 0]).astype(np.float32)


def build_features(clip_sim: np.ndarray, clap_sim: np.ndarray) -> np.ndarray:
    clip_rank = dense_ranks(clip_sim)
    clap_rank = dense_ranks(clap_sim)
    clip_rrf = 1.0 / (RRF_K + clip_rank)
    clap_rrf = 1.0 / (RRF_K + clap_rank)
    clip_margin = np.repeat(margins(clip_sim)[:, None], clip_sim.shape[1], axis=1)
    clap_margin = np.repeat(margins(clap_sim)[:, None], clap_sim.shape[1], axis=1)
    features = np.stack(
        [
            clip_sim,
            clap_sim,
            np.maximum(clip_sim, clap_sim),
            np.minimum(clip_sim, clap_sim),
            clip_sim - clap_sim,
            clip_sim * clap_sim,
            clip_rrf,
            clap_rrf,
            clip_rrf + clap_rrf,
            np.abs(clip_rank - clap_rank) / clip_sim.shape[1],
            clip_margin,
            clap_margin,
        ],
        axis=2,
    )
    return features.reshape(-1, features.shape[-1])


def labels_for_targets(targets: list[int], candidate_count: int) -> np.ndarray:
    labels = np.zeros((len(targets), candidate_count), dtype=np.int32)
    labels[np.arange(len(targets)), targets] = 1
    return labels.reshape(-1)


def rank_targets(scores: np.ndarray, targets: list[int]) -> tuple[list[int], list[int]]:
    ranks = []
    top1 = []
    for row_idx, target_idx in enumerate(targets):
        order = np.argsort(-scores[row_idx])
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


def summarize(
    split: str,
    caption_type: str,
    condition: str,
    ranks: list[int],
    top1: list[int],
    original_top1: list[int],
    candidate_count: int,
) -> dict:
    r1 = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5 = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr = [1.0 / rank for rank in ranks]
    invariant = [1.0 if a == b else 0.0 for a, b in zip(top1, original_top1)]
    r1_low, r1_high = bootstrap_interval(r1)
    inv_low, inv_high = bootstrap_interval(invariant)
    return {
        "split": split,
        "caption_type": caption_type,
        "condition": condition,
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
        "top1_invariance_ci_low": inv_low,
        "top1_invariance_ci_high": inv_high,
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

    metrics = []
    rank_rows = []
    coefficient_rows = []

    for caption_type in CAPTION_FIELDS:
        val = split_cache["val"]
        train_queries, train_targets, _ = collect_queries(val["records"], val["video_ids"], caption_type, val["id_to_idx"])
        clip_text = encode_clip_texts(clip_model, clip_processor, device, train_queries).numpy()
        clap_text = encode_clap_texts(clap_model, clap_processor, device, train_queries).numpy()
        train_clip_sim = row_zscore(clip_text @ val["clip_image"].T)
        train_clap_sim = row_zscore(clap_text @ val["clap_audio"].T)
        x_train = build_features(train_clip_sim, train_clap_sim)
        y_train = labels_for_targets(train_targets, len(val["video_ids"]))

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.25,
                class_weight="balanced",
                max_iter=1000,
                random_state=7,
                solver="lbfgs",
            ),
        )
        model.fit(x_train, y_train)
        logreg = model.named_steps["logisticregression"]
        coefficient_rows.append(
            {
                "caption_type": caption_type,
                "intercept": float(logreg.intercept_[0]),
                **{f"coef_{idx}": float(value) for idx, value in enumerate(logreg.coef_[0])},
            }
        )

        for split in ["val", "test"]:
            cache = split_cache[split]
            queries, targets, metadata = collect_queries(cache["records"], cache["video_ids"], caption_type, cache["id_to_idx"])
            clip_text = encode_clip_texts(clip_model, clip_processor, device, queries).numpy()
            clap_text = encode_clap_texts(clap_model, clap_processor, device, queries).numpy()
            clip_sim = row_zscore(clip_text @ cache["clip_image"].T)
            clap_sim = row_zscore(clap_text @ cache["clap_audio"].T)
            perm = np.roll(np.arange(len(cache["video_ids"])), 1)

            conditions = {
                "original": (clip_sim, clap_sim),
                "audio_swapped": (clip_sim, clap_sim[:, perm]),
                "visual_swapped": (clip_sim[:, perm], clap_sim),
            }

            original_scores = model.predict_proba(build_features(clip_sim, clap_sim))[:, 1].reshape(len(targets), -1)
            original_ranks, original_top1 = rank_targets(original_scores, targets)

            for condition, (condition_clip, condition_clap) in conditions.items():
                if condition == "original":
                    scores = original_scores
                    ranks, top1 = original_ranks, original_top1
                else:
                    scores = model.predict_proba(build_features(condition_clip, condition_clap))[:, 1].reshape(len(targets), -1)
                    ranks, top1 = rank_targets(scores, targets)
                metrics.append(
                    summarize(
                        split,
                        caption_type,
                        condition,
                        ranks,
                        top1,
                        original_top1,
                        len(cache["video_ids"]),
                    )
                )
                for query_idx, rank in enumerate(ranks):
                    rank_rows.append(
                        {
                            "split": split,
                            "caption_type": caption_type,
                            "condition": condition,
                            "video_id": metadata[query_idx]["video_id"],
                            "caption_index": metadata[query_idx]["caption_index"],
                            "rank": rank,
                            "top1_video_id": cache["video_ids"][top1[query_idx]],
                            "target_score": float(scores[query_idx, targets[query_idx]]),
                            "top1_score": float(scores[query_idx, top1[query_idx]]),
                        }
                    )

    write_csv(OUT_DIR / "metrics.csv", metrics)
    write_csv(OUT_DIR / "ranks.csv", rank_rows)
    write_csv(OUT_DIR / "coefficients.csv", coefficient_rows)

    md = ["# Modality-Calibrated Reranking\n"]
    md.append("Validation-trained logistic rerankers over frozen CLIP/CLAP z-scores, reciprocal-rank features, margins, and branch-agreement features.\n")
    md.append("## Test Split\n")
    md.append("| Query factor | Condition | R@1 | R@5 | MRR | Median rank | Top-1 invariance |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    for row in metrics:
        if row["split"] != "test":
            continue
        md.append(
            f"| {label[row['caption_type']]} | {row['condition']} | {fmt(row['recall_at_1'])} | "
            f"{fmt(row['recall_at_5'])} | {fmt(row['mrr'])} | {row['median_rank']:.0f} | {fmt(row['top1_invariance'])} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"device={device}")
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'ranks.csv'}")
    print(f"Wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
