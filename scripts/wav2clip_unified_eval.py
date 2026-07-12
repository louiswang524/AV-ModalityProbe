import argparse
import csv
import json
from pathlib import Path

import av
import numpy as np
import torch
import wav2clip
from transformers import CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
OUT_DIR = ROOT / "data" / "results" / "wav2clip_unified_eval"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TARGET_RATE = 16_000
MAX_SECONDS = 10


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def row_zscore(sim: np.ndarray) -> np.ndarray:
    mean = sim.mean(axis=1, keepdims=True)
    std = sim.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    return (sim - mean) / std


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
    audio = np.concatenate(samples)[:max_samples]
    if len(audio) < max_samples:
        audio = np.pad(audio, (0, max_samples - len(audio)))
    return audio.astype("float32")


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
        batch = texts[start : start + batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_wav2clip_audios(model, paths: list[Path], batch_size: int = 8) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        audios = np.stack([load_audio(path) for path in paths[start : start + batch_size]], axis=0)
        feats = wav2clip.embed_audio(audios, model)
        feats = torch.from_numpy(feats)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def rank_targets(similarities: np.ndarray, target_indices: list[int]) -> list[int]:
    ranks = []
    for row_idx, target_idx in enumerate(target_indices):
        order = np.argsort(-similarities[row_idx])
        ranks.append(int(np.where(order == target_idx)[0][0]) + 1)
    return ranks


def bootstrap_interval(values: list[float], seed: int = 7, samples: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = []
    for _ in range(samples):
        idx = rng.integers(0, len(arr), len(arr))
        means.append(float(arr[idx].mean()))
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def summarize(split: str, caption_type: str, model_name: str, alpha: str, candidate_count: int, ranks: list[int]) -> dict:
    n = len(ranks)
    r1 = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5 = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr = [1.0 / rank for rank in ranks]
    r1_low, r1_high = bootstrap_interval(r1)
    r5_low, r5_high = bootstrap_interval(r5)
    mrr_low, mrr_high = bootstrap_interval(mrr)
    return {
        "split": split,
        "caption_type": caption_type,
        "model": model_name,
        "alpha_clip_vision": alpha,
        "queries": n,
        "candidate_videos": candidate_count,
        "recall_at_1": sum(r1) / n,
        "recall_at_1_ci_low": r1_low,
        "recall_at_1_ci_high": r1_high,
        "recall_at_5": sum(r5) / n,
        "recall_at_5_ci_low": r5_low,
        "recall_at_5_ci_high": r5_high,
        "mrr": sum(mrr) / n,
        "mrr_ci_low": mrr_low,
        "mrr_ci_high": mrr_high,
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--audio-device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = OUT_DIR if not args.limit else ROOT / "data" / "results" / "wav2clip_unified_eval_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(args.device)
    clip_model.eval()

    wav_model = wav2clip.get_model(device=args.audio_device)
    wav_model.eval()

    metrics = []
    rank_rows = []
    for split in args.splits:
        records = load_records(split)
        video_ids = sorted(records)
        if args.limit:
            video_ids = video_ids[: args.limit]
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        clip_image = encode_clip_images(clip_model, clip_processor, args.device, paths)
        wav_audio = encode_wav2clip_audios(wav_model, paths)
        id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}

        for caption_type in CAPTION_FIELDS:
            queries = []
            targets = []
            for video_id in video_ids:
                for idx, caption in enumerate(records[video_id].get(caption_type, []) or []):
                    queries.append({"video_id": video_id, "caption_index": idx, "caption": normalize(caption)})
                    targets.append(id_to_idx[video_id])

            clip_text = encode_clip_texts(clip_model, clip_processor, args.device, [q["caption"] for q in queries])
            vision_sim = clip_text.numpy() @ clip_image.numpy().T
            audio_sim = clip_text.numpy() @ wav_audio.numpy().T

            for model_name, alpha, sim in [
                ("CLIP vision", "1.0", vision_sim),
                ("Wav2CLIP audio", "0.0", audio_sim),
            ]:
                ranks = rank_targets(sim, targets)
                metrics.append(summarize(split, caption_type, model_name, alpha, len(video_ids), ranks))
                for query, rank in zip(queries, ranks):
                    rank_rows.append(
                        {
                            "split": split,
                            "caption_type": caption_type,
                            "model": model_name,
                            "alpha_clip_vision": alpha,
                            "video_id": query["video_id"],
                            "caption_index": query["caption_index"],
                            "rank": rank,
                        }
                    )

            vision_z = row_zscore(vision_sim)
            audio_z = row_zscore(audio_sim)
            for alpha in ALPHAS:
                fused = alpha * vision_z + (1.0 - alpha) * audio_z
                ranks = rank_targets(fused, targets)
                metrics.append(summarize(split, caption_type, "CLIP+Wav2CLIP", f"{alpha:.2f}", len(video_ids), ranks))

    metrics_path = out_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    ranks_path = out_dir / "ranks.csv"
    with ranks_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rank_rows)

    print(f"clip_device={args.device}")
    print(f"wav2clip_device={args.audio_device}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {ranks_path}")


if __name__ == "__main__":
    main()
