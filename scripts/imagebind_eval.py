import argparse
import csv
import json
import wave
from pathlib import Path

import av
import numpy as np
import torch
from imagebind import data as imagebind_data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
CACHE_DIR = ROOT / "data" / "cache" / "imagebind"
CHECKPOINT = ROOT / ".checkpoints" / "imagebind_huge.pth"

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


def ensure_first_frame(video_path: Path, image_path: Path) -> Path:
    if image_path.exists():
        return image_path
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            frame.to_image().convert("RGB").save(image_path, quality=95)
            return image_path
    raise RuntimeError(f"No frame decoded: {video_path}")


def ensure_audio_wav(video_path: Path, audio_path: Path) -> Path:
    if audio_path.exists():
        return audio_path
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    total = 0
    max_samples = TARGET_RATE * MAX_SECONDS
    with av.open(str(video_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream: {video_path}")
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
        raise RuntimeError(f"No audio decoded: {video_path}")
    audio = np.concatenate(samples)[:max_samples]
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype("<i2")
    with wave.open(str(audio_path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(TARGET_RATE)
        f.writeframes(pcm.tobytes())
    return audio_path


def load_imagebind(device: str):
    print("Constructing ImageBind huge...", flush=True)
    model = imagebind_model.imagebind_huge(pretrained=False)
    print(f"Loading checkpoint with mmap: {CHECKPOINT}", flush=True)
    state = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
    print("Assigning checkpoint weights...", flush=True)
    model.load_state_dict(state, strict=False, assign=True)
    model.eval()
    print(f"Moving model to {device}...", flush=True)
    return model.to(device)


def encode_paths(model, device: str, modality: str, paths: list[Path], batch_size: int) -> torch.Tensor:
    batches = []
    key = ModalityType.VISION if modality == "vision" else ModalityType.AUDIO
    transform = (
        imagebind_data.load_and_transform_vision_data
        if modality == "vision"
        else imagebind_data.load_and_transform_audio_data
    )
    for start in range(0, len(paths), batch_size):
        batch_paths = [str(path) for path in paths[start : start + batch_size]]
        inputs = {key: transform(batch_paths, device)}
        with torch.inference_mode():
            feats = model(inputs)[key]
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def encode_texts(model, device: str, texts: list[str], batch_size: int) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = {ModalityType.TEXT: imagebind_data.load_and_transform_text(batch, device)}
        with torch.inference_mode():
            feats = model(inputs)[ModalityType.TEXT]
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
        "alpha_vision": alpha,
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
    parser.add_argument("--limit", type=int, default=0, help="Limit videos per split for smoke tests.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--media-batch-size", type=int, default=1)
    parser.add_argument("--text-batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ROOT / "data" / "results" / ("imagebind_eval_smoke" if args.limit else "imagebind_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing ImageBind checkpoint: {CHECKPOINT}")

    model = load_imagebind(args.device)
    metrics = []
    rank_rows = []

    for split in args.splits:
        print(f"Split {split}: preparing media cache", flush=True)
        records = load_records(split)
        video_ids = sorted(records)
        if args.limit:
            video_ids = video_ids[: args.limit]
        image_paths = []
        audio_paths = []
        for video_id in video_ids:
            video_path = VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4"
            image_paths.append(ensure_first_frame(video_path, CACHE_DIR / "frames" / split / f"{video_id}.jpg"))
            audio_paths.append(ensure_audio_wav(video_path, CACHE_DIR / "audio16k" / split / f"{video_id}.wav"))

        print(f"Split {split}: encoding {len(image_paths)} vision items", flush=True)
        vision_features = encode_paths(model, args.device, "vision", image_paths, args.media_batch_size)
        print(f"Split {split}: encoding {len(audio_paths)} audio items", flush=True)
        audio_features = encode_paths(model, args.device, "audio", audio_paths, args.media_batch_size)
        id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}

        for caption_type in CAPTION_FIELDS:
            print(f"Split {split}: encoding text for {caption_type}", flush=True)
            queries = []
            targets = []
            for video_id in video_ids:
                for idx, caption in enumerate(records[video_id].get(caption_type, []) or []):
                    queries.append({"video_id": video_id, "caption_index": idx, "caption": normalize(caption)})
                    targets.append(id_to_idx[video_id])

            text_features = encode_texts(model, args.device, [q["caption"] for q in queries], args.text_batch_size)
            vision_sim = text_features.numpy() @ vision_features.numpy().T
            audio_sim = text_features.numpy() @ audio_features.numpy().T

            for model_name, alpha, sim in [
                ("ImageBind vision", "1.0", vision_sim),
                ("ImageBind audio", "0.0", audio_sim),
            ]:
                ranks = rank_targets(sim, targets)
                metrics.append(summarize(split, caption_type, model_name, alpha, len(video_ids), ranks))
                for query, rank in zip(queries, ranks):
                    rank_rows.append(
                        {
                            "split": split,
                            "caption_type": caption_type,
                            "model": model_name,
                            "alpha_vision": alpha,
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
                metrics.append(summarize(split, caption_type, "ImageBind vision+audio", f"{alpha:.2f}", len(video_ids), ranks))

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

    print(f"device={args.device}")
    print(f"checkpoint={CHECKPOINT}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {ranks_path}")


if __name__ == "__main__":
    main()
