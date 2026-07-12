import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
OUT_DIR = ROOT / "data" / "results" / "qkv_av_fusion"
CACHE_DIR = OUT_DIR / "feature_cache"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

TARGET_RATE = 48_000
WINDOW_SECONDS = 10
STRIDE_SECONDS = 5
FEATURE_VERSION = "v1_clip_frame_clap_temporal"


def normalize_text(text: str) -> str:
    return " ".join(str(text).split())


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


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
    if len(audio) <= window:
        return [audio]
    starts = list(range(0, max(1, len(audio) - window + 1), stride))
    last_start = max(0, len(audio) - window)
    if starts[-1] != last_start:
        starts.append(last_start)
    return [audio[start : start + window] for start in starts]


def collect_queries(records: dict, video_ids: list[str], caption_type: str, id_to_idx: dict[str, int]) -> tuple[list[str], list[int], list[dict]]:
    queries = []
    targets = []
    metadata = []
    for video_id in video_ids:
        for caption_index, caption in enumerate(records[video_id].get(caption_type, []) or []):
            queries.append(normalize_text(caption))
            targets.append(id_to_idx[video_id])
            metadata.append({"video_id": video_id, "caption_index": caption_index})
    return queries, targets, metadata


def encode_clip_images(model, processor, device, paths: list[Path], batch_size: int = 32) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        images = [load_first_frame(path) for path in paths[start : start + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_clip_texts(model, processor, device, texts: list[str], batch_size: int = 64) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        inputs = processor(text=texts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_clap_texts(model, processor, device, texts: list[str], batch_size: int = 64) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        inputs = processor(text=texts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_clap_segments(model, processor, device, paths: list[Path], batch_size: int = 16) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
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
        inputs = processor(
            audio=all_segments[start : start + batch_size],
            sampling_rate=TARGET_RATE,
            return_tensors="pt",
            padding=True,
        ).to(device)
        with torch.no_grad():
            feats = model.get_audio_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0), torch.tensor(segment_to_video, dtype=torch.long), segment_counts


def build_video_tensors(clip_image: torch.Tensor, clap_segments: torch.Tensor, segment_to_video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    video_count = clip_image.shape[0]
    groups = [torch.where(segment_to_video == idx)[0] for idx in range(video_count)]
    max_audio = max(len(idx) for idx in groups)
    audio = torch.zeros(video_count, max_audio, clap_segments.shape[1], dtype=torch.float32)
    audio_mask = torch.zeros(video_count, max_audio, dtype=torch.bool)
    for video_idx, indices in enumerate(groups):
        audio[video_idx, : len(indices)] = clap_segments[indices]
        audio_mask[video_idx, : len(indices)] = True
    return clip_image.float(), audio, audio_mask


def load_or_build_features(device: str, refresh_cache: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{FEATURE_VERSION}.pt"
    if cache_path.exists() and not refresh_cache:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
    clip_model.eval()

    clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused", use_safetensors=True).to(device)
    clap_model.eval()

    cache = {"version": FEATURE_VERSION, "splits": {}}
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = sorted(records)
        id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        clip_image = encode_clip_images(clip_model, clip_processor, device, paths)
        clap_segments, segment_to_video, segment_counts = encode_clap_segments(clap_model, clap_processor, device, paths)
        video_clip, video_audio, audio_mask = build_video_tensors(clip_image, clap_segments, segment_to_video)

        cache["splits"][split] = {
            "video_ids": video_ids,
            "video_clip": video_clip,
            "video_audio": video_audio,
            "audio_mask": audio_mask,
            "segment_counts": segment_counts,
            "queries": {},
        }
        for caption_type in CAPTION_FIELDS:
            texts, targets, metadata = collect_queries(records, video_ids, caption_type, id_to_idx)
            cache["splits"][split]["queries"][caption_type] = {
                "texts": texts,
                "targets": torch.tensor(targets, dtype=torch.long),
                "metadata": metadata,
                "clip_text": encode_clip_texts(clip_model, clip_processor, device, texts),
                "clap_text": encode_clap_texts(clap_model, clap_processor, device, texts),
            }
    torch.save(cache, cache_path)
    return cache


class QKVAVFusion(nn.Module):
    def __init__(self, clip_dim: int, clap_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        text_dim = clip_dim + clap_dim
        self.text_q = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.text_out = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.visual_k = nn.Linear(clip_dim, hidden_dim)
        self.visual_v = nn.Linear(clip_dim, hidden_dim)
        self.audio_k = nn.Linear(clap_dim, hidden_dim)
        self.audio_v = nn.Linear(clap_dim, hidden_dim)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def score_matrix(
        self,
        clip_text: torch.Tensor,
        clap_text: torch.Tensor,
        video_clip: torch.Tensor,
        video_audio: torch.Tensor,
        audio_mask: torch.Tensor,
    ) -> torch.Tensor:
        text = torch.cat([clip_text, clap_text], dim=-1)
        q = F.normalize(self.text_q(text), dim=-1)
        text_z = F.normalize(self.text_out(text), dim=-1)

        visual_k = self.visual_k(video_clip).unsqueeze(1)
        visual_v = self.visual_v(video_clip).unsqueeze(1)
        audio_k = self.audio_k(video_audio)
        audio_v = self.audio_v(video_audio)
        keys = torch.cat([visual_k, audio_k], dim=1)
        values = torch.cat([visual_v, audio_v], dim=1)
        token_mask = torch.cat(
            [torch.ones(video_clip.shape[0], 1, dtype=torch.bool, device=video_clip.device), audio_mask],
            dim=1,
        )

        logits = torch.einsum("qd,vtd->qvt", q, keys) / math.sqrt(keys.shape[-1])
        logits = logits.masked_fill(~token_mask.unsqueeze(0), -1e4)
        weights = torch.softmax(logits, dim=-1)
        attended = torch.einsum("qvt,vtd->qvd", weights, values)
        fused = F.normalize(self.out(attended), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * torch.einsum("qd,qvd->qv", text_z, fused)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rank_targets(scores: np.ndarray, targets: np.ndarray) -> tuple[list[int], list[int]]:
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


def summarize(seed: int, split: str, caption_type: str, condition: str, ranks: list[int], top1: list[int], original_top1: list[int], candidate_count: int) -> dict:
    r1 = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5 = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr = [1.0 / rank for rank in ranks]
    invariant = [1.0 if a == b else 0.0 for a, b in zip(top1, original_top1)]
    r1_low, r1_high = bootstrap_interval(r1, seed=seed + 7)
    return {
        "seed": seed,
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
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_query_dataset(split_data: dict, caption_types: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    clip_texts = []
    clap_texts = []
    targets = []
    labels = []
    for caption_type in caption_types:
        q = split_data["queries"][caption_type]
        clip_texts.append(q["clip_text"])
        clap_texts.append(q["clap_text"])
        targets.append(q["targets"])
        labels.extend([caption_type] * len(q["targets"]))
    return torch.cat(clip_texts), torch.cat(clap_texts), torch.cat(targets), labels


def make_subset_query_dataset(split_data: dict, caption_types: list[str], old_to_new: dict[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    clip_texts = []
    clap_texts = []
    targets = []
    labels = []
    for caption_type in caption_types:
        q = split_data["queries"][caption_type]
        keep = [idx for idx, target in enumerate(q["targets"].tolist()) if int(target) in old_to_new]
        if not keep:
            continue
        keep_t = torch.tensor(keep, dtype=torch.long)
        clip_texts.append(q["clip_text"][keep_t])
        clap_texts.append(q["clap_text"][keep_t])
        targets.append(torch.tensor([old_to_new[int(q["targets"][idx])] for idx in keep], dtype=torch.long))
        labels.extend([caption_type] * len(keep))
    return torch.cat(clip_texts), torch.cat(clap_texts), torch.cat(targets), labels


def subset_video_data(split_data: dict, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        split_data["video_clip"][indices],
        split_data["video_audio"][indices],
        split_data["audio_mask"][indices],
    )


def eval_subset(model: QKVAVFusion, clip_text: torch.Tensor, clap_text: torch.Tensor, targets: torch.Tensor, video_clip: torch.Tensor, video_audio: torch.Tensor, audio_mask: torch.Tensor, device: str, max_queries: int | None = None) -> tuple[float, float]:
    model.eval()
    if max_queries is not None and len(targets) > max_queries:
        idx = torch.arange(max_queries)
        clip_text = clip_text[idx]
        clap_text = clap_text[idx]
        targets = targets[idx]
    batches = []
    with torch.no_grad():
        for start in range(0, len(targets), 256):
            batches.append(
                model.score_matrix(
                    clip_text[start : start + 256].to(device),
                    clap_text[start : start + 256].to(device),
                    video_clip.to(device),
                    video_audio.to(device),
                    audio_mask.to(device),
                ).cpu()
            )
    scores = torch.cat(batches).numpy()
    ranks, _ = rank_targets(scores, targets.numpy())
    r1 = sum(rank <= 1 for rank in ranks) / len(ranks)
    r5 = sum(rank <= 5 for rank in ranks) / len(ranks)
    model.train()
    return r1, r5


def train_one_seed(cache: dict, seed: int, args: argparse.Namespace, device: str) -> tuple[QKVAVFusion, list[dict]]:
    set_seed(seed)
    val = cache["splits"]["val"]
    all_video_indices = torch.randperm(len(val["video_ids"]))
    calib_count = min(args.calib_videos, len(all_video_indices) // 2)
    calib_indices = all_video_indices[:calib_count].sort().values
    train_indices = all_video_indices[calib_count:].sort().values
    train_old_to_new = {int(old): new for new, old in enumerate(train_indices.tolist())}
    calib_old_to_new = {int(old): new for new, old in enumerate(calib_indices.tolist())}

    clip_text, clap_text, targets, labels = make_subset_query_dataset(val, CAPTION_FIELDS, train_old_to_new)
    calib_clip_text, calib_clap_text, calib_targets, _ = make_subset_query_dataset(val, CAPTION_FIELDS, calib_old_to_new)
    model = QKVAVFusion(
        clip_dim=val["video_clip"].shape[-1],
        clap_dim=val["video_audio"].shape[-1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    video_clip, video_audio, audio_mask = subset_video_data(val, train_indices)
    video_clip = video_clip.to(device)
    video_audio = video_audio.to(device)
    audio_mask = audio_mask.to(device)
    calib_video_clip, calib_video_audio, calib_audio_mask = subset_video_data(val, calib_indices)
    clip_text = clip_text.to(device)
    clap_text = clap_text.to(device)
    targets = targets.to(device)

    history = []
    indices = torch.arange(len(targets))
    best_state = None
    best_key = None
    for epoch in range(1, args.epochs + 1):
        perm = indices[torch.randperm(len(indices))]
        losses = []
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            scores = model.score_matrix(clip_text[idx], clap_text[idx], video_clip, video_audio, audio_mask)
            loss = F.cross_entropy(scores, targets[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            train_r1, train_r5 = eval_subset(
                model,
                clip_text.detach().cpu(),
                clap_text.detach().cpu(),
                targets.detach().cpu(),
                video_clip.detach().cpu(),
                video_audio.detach().cpu(),
                audio_mask.detach().cpu(),
                device,
                max_queries=args.eval_queries,
            )
            calib_r1, calib_r5 = eval_subset(
                model,
                calib_clip_text,
                calib_clap_text,
                calib_targets,
                calib_video_clip,
                calib_video_audio,
                calib_audio_mask,
                device,
                max_queries=None,
            )
            key = (calib_r1, calib_r5, -epoch)
            if best_key is None or key > best_key:
                best_key = key
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            history.append(
                {
                    "seed": seed,
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "train_subset_r1": train_r1,
                    "train_subset_r5": train_r5,
                    "calib_subset_r1": calib_r1,
                    "calib_subset_r5": calib_r5,
                }
            )
            print(
                f"seed={seed} epoch={epoch} loss={np.mean(losses):.4f} "
                f"train_r1={train_r1:.3f} train_r5={train_r5:.3f} "
                f"calib_r1={calib_r1:.3f} calib_r5={calib_r5:.3f}"
            )
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def evaluate(model: QKVAVFusion, cache: dict, seed: int, device: str) -> tuple[list[dict], list[dict]]:
    metrics = []
    rank_rows = []
    for split in ["val", "test"]:
        split_data = cache["splits"][split]
        video_clip = split_data["video_clip"].to(device)
        video_audio = split_data["video_audio"].to(device)
        audio_mask = split_data["audio_mask"].to(device)
        perm = torch.roll(torch.arange(len(split_data["video_ids"]), device=device), 1)
        conditions = {
            "original": (video_clip, video_audio, audio_mask),
            "audio_swapped": (video_clip, video_audio[perm], audio_mask[perm]),
            "visual_swapped": (video_clip[perm], video_audio, audio_mask),
        }
        for caption_type in CAPTION_FIELDS:
            q = split_data["queries"][caption_type]
            clip_text = q["clip_text"].to(device)
            clap_text = q["clap_text"].to(device)
            targets = q["targets"].numpy()
            original_scores = None
            original_top1 = None
            condition_scores = {}
            with torch.no_grad():
                for condition, (c_video_clip, c_video_audio, c_audio_mask) in conditions.items():
                    batches = []
                    for start in range(0, len(targets), 256):
                        scores = model.score_matrix(
                            clip_text[start : start + 256],
                            clap_text[start : start + 256],
                            c_video_clip,
                            c_video_audio,
                            c_audio_mask,
                        )
                        batches.append(scores.cpu())
                    condition_scores[condition] = torch.cat(batches).numpy()
            original_scores = condition_scores["original"]
            _, original_top1 = rank_targets(original_scores, targets)
            for condition, scores in condition_scores.items():
                ranks, top1 = rank_targets(scores, targets)
                metrics.append(summarize(seed, split, caption_type, condition, ranks, top1, original_top1, len(split_data["video_ids"])))
                for query_idx, rank in enumerate(ranks):
                    rank_rows.append(
                        {
                            "seed": seed,
                            "split": split,
                            "caption_type": caption_type,
                            "condition": condition,
                            "video_id": q["metadata"][query_idx]["video_id"],
                            "caption_index": q["metadata"][query_idx]["caption_index"],
                            "rank": rank,
                            "top1_video_id": split_data["video_ids"][top1[query_idx]],
                            "target_score": float(scores[query_idx, targets[query_idx]]),
                            "top1_score": float(scores[query_idx, top1[query_idx]]),
                        }
                    )
    return metrics, rank_rows


def fmt(x: float) -> str:
    return f"{x:.3f}"


def write_summary(metrics: list[dict], history: list[dict], args: argparse.Namespace) -> None:
    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    md = ["# QKV AV Fusion\n"]
    md.append(
        "A trainable cross-attention head maps caption embeddings to Q and video evidence tokens "
        "(CLIP first-frame visual token plus temporal CLAP audio-window tokens) to K/V. "
        "The frozen encoders stay fixed; only projection, attention, and temperature parameters are trained.\n"
    )
    md.append("## Config\n")
    md.append(f"- Seeds: {', '.join(str(seed) for seed in args.seeds)}")
    md.append(f"- Epochs: {args.epochs}")
    md.append(f"- Hidden dim: {args.hidden_dim}")
    md.append(f"- Batch size: {args.batch_size}")
    md.append(f"- LR: {args.lr}")
    md.append(f"- Held-out validation videos for early selection: {args.calib_videos}")
    md.append(f"- Audio windows: {WINDOW_SECONDS}s with {STRIDE_SECONDS}s stride")
    md.append("\n## Test Split\n")
    md.append("| Seed | Query factor | Condition | R@1 | R@5 | MRR | Median rank | Top-1 invariance |")
    md.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in metrics:
        if row["split"] != "test":
            continue
        md.append(
            f"| {row['seed']} | {label[row['caption_type']]} | {row['condition']} | "
            f"{fmt(row['recall_at_1'])} | {fmt(row['recall_at_5'])} | {fmt(row['mrr'])} | "
            f"{row['median_rank']:.0f} | {fmt(row['top1_invariance'])} |"
        )
    md.append("\n## Training Trace\n")
    md.append("| Seed | Epoch | Loss | Train R@1 | Train R@5 | Calib R@1 | Calib R@5 |")
    md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in history:
        md.append(
            f"| {row['seed']} | {row['epoch']} | {fmt(row['loss'])} | "
            f"{fmt(row['train_subset_r1'])} | {fmt(row['train_subset_r5'])} | "
            f"{fmt(row['calib_subset_r1'])} | {fmt(row['calib_subset_r5'])} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--eval-queries", type=int, default=512)
    parser.add_argument("--calib-videos", type=int, default=40)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = load_or_build_features(device, refresh_cache=args.refresh_cache)
    all_metrics = []
    all_ranks = []
    all_history = []
    for seed in args.seeds:
        model, history = train_one_seed(cache, seed, args, device)
        metrics, ranks = evaluate(model, cache, seed, device)
        all_history.extend(history)
        all_metrics.extend(metrics)
        all_ranks.extend(ranks)
        torch.save(model.state_dict(), OUT_DIR / f"qkv_av_fusion_seed{seed}.pt")

    write_csv(OUT_DIR / "metrics.csv", all_metrics)
    write_csv(OUT_DIR / "ranks.csv", all_ranks)
    write_csv(OUT_DIR / "training_history.csv", all_history)
    write_summary(all_metrics, all_history, args)
    print(f"device={device}")
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
