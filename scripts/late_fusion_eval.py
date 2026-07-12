import csv
import json
from pathlib import Path

import av
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
OUT_DIR = ROOT / "data" / "results" / "late_fusion_eval"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TARGET_RATE = 48_000
MAX_SECONDS = 10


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


def rank_targets(similarities: np.ndarray, target_indices: list[int]) -> list[int]:
    ranks = []
    for row_idx, target_idx in enumerate(target_indices):
        order = np.argsort(-similarities[row_idx])
        ranks.append(int(np.where(order == target_idx)[0][0]) + 1)
    return ranks


def summarize(split: str, caption_type: str, alpha: float, candidate_count: int, ranks: list[int]) -> dict:
    n = len(ranks)
    return {
        "split": split,
        "caption_type": caption_type,
        "alpha_clip": alpha,
        "queries": n,
        "candidate_videos": candidate_count,
        "recall_at_1": sum(rank <= 1 for rank in ranks) / n,
        "recall_at_5": sum(rank <= 5 for rank in ranks) / n,
        "mrr": sum(1 / rank for rank in ranks) / n,
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
    clip_model.eval()

    clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused", use_safetensors=True).to(device)
    clap_model.eval()

    metrics = []
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = sorted(records)
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        clip_image = encode_clip_images(clip_model, clip_processor, device, paths)
        clap_audio = encode_clap_audios(clap_model, clap_processor, device, paths)
        id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}

        for caption_type in CAPTION_FIELDS:
            queries = []
            targets = []
            for video_id in video_ids:
                for caption in records[video_id].get(caption_type, []) or []:
                    queries.append(normalize(caption))
                    targets.append(id_to_idx[video_id])

            clip_text = encode_clip_texts(clip_model, clip_processor, device, queries)
            clap_text = encode_clap_texts(clap_model, clap_processor, device, queries)
            clip_sim = row_zscore(clip_text.numpy() @ clip_image.numpy().T)
            clap_sim = row_zscore(clap_text.numpy() @ clap_audio.numpy().T)

            for alpha in ALPHAS:
                fused = alpha * clip_sim + (1.0 - alpha) * clap_sim
                ranks = rank_targets(fused, targets)
                metrics.append(summarize(split, caption_type, alpha, len(video_ids), ranks))

    metrics_path = OUT_DIR / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    print(f"device={device}")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()

