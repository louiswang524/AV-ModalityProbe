import csv
import json
from pathlib import Path

import av
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
SMOKE_DIR = ROOT / "data" / "videos_smoke"
OUT_DIR = ROOT / "data" / "results" / "clap_audio_smoke"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

TARGET_RATE = 48_000
MAX_SECONDS = 10


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def smoke_video_ids(split: str, n: int = 10) -> list[str]:
    return sorted(load_records(split))[:n]


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def load_audio(path: Path) -> np.ndarray:
    samples = []
    max_samples = TARGET_RATE * MAX_SECONDS
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream: {path}")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_RATE)
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                arr = arr.reshape(-1).astype("float32")
                samples.append(arr)
                if sum(len(x) for x in samples) >= max_samples:
                    break
            if sum(len(x) for x in samples) >= max_samples:
                break
    if not samples:
        raise RuntimeError(f"No audio decoded: {path}")
    audio = np.concatenate(samples)[:max_samples]
    return audio


def encode_audios(model, processor, device, audio_rows: list[dict]) -> torch.Tensor:
    audios = [load_audio(Path(row["path"])) for row in audio_rows]
    inputs = processor(audios=audios, sampling_rate=TARGET_RATE, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        feats = model.get_audio_features(**inputs)
    return l2_normalize(feats).cpu()


def encode_texts(model, processor, device, texts: list[str], batch_size: int = 32) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        batches.append(l2_normalize(feats).cpu())
    return torch.cat(batches, dim=0)


def rank_targets(similarities: np.ndarray, target_indices: list[int]) -> list[int]:
    ranks = []
    for row_idx, target_idx in enumerate(target_indices):
        order = np.argsort(-similarities[row_idx])
        ranks.append(int(np.where(order == target_idx)[0][0]) + 1)
    return ranks


def summarize(split: str, caption_type: str, ranks: list[int]) -> dict:
    n = len(ranks)
    return {
        "split": split,
        "caption_type": caption_type,
        "queries": n,
        "candidate_videos": 10,
        "recall_at_1": sum(rank <= 1 for rank in ranks) / n,
        "recall_at_5": sum(rank <= 5 for rank in ranks) / n,
        "mrr": sum(1 / rank for rank in ranks) / n,
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "laion/clap-htsat-unfused"
    processor = ClapProcessor.from_pretrained(model_name)
    model = ClapModel.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval()

    metrics = []
    rank_rows = []
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = smoke_video_ids(split)
        audio_rows = [
            {
                "split": split,
                "video_id": video_id,
                "path": str(SMOKE_DIR / f"{split}_videos" / f"{video_id}.mp4"),
            }
            for video_id in video_ids
        ]
        audio_features = encode_audios(model, processor, device, audio_rows)
        id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}

        for caption_type in CAPTION_FIELDS:
            queries = []
            targets = []
            for video_id in video_ids:
                for idx, caption in enumerate(records[video_id].get(caption_type, []) or []):
                    queries.append(
                        {
                            "video_id": video_id,
                            "caption_index": idx,
                            "caption": normalize(caption),
                        }
                    )
                    targets.append(id_to_idx[video_id])

            text_features = encode_texts(model, processor, device, [q["caption"] for q in queries])
            sim = text_features.numpy() @ audio_features.numpy().T
            ranks = rank_targets(sim, targets)
            metrics.append(summarize(split, caption_type, ranks))
            for query, rank in zip(queries, ranks):
                rank_rows.append(
                    {
                        "split": split,
                        "caption_type": caption_type,
                        "video_id": query["video_id"],
                        "caption_index": query["caption_index"],
                        "rank": rank,
                    }
                )

    metrics_path = OUT_DIR / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    ranks_path = OUT_DIR / "ranks.csv"
    with ranks_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rank_rows)

    print(f"device={device}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {ranks_path}")


if __name__ == "__main__":
    main()

