import csv
import json
from pathlib import Path

import av
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
SMOKE_DIR = ROOT / "data" / "videos_smoke"
OUT_DIR = ROOT / "data" / "results" / "clip_visual_smoke"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def smoke_video_ids(split: str, n: int = 10) -> list[str]:
    return sorted(load_records(split))[:n]


def load_first_frame(path: Path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            return frame.to_image().convert("RGB")
    raise RuntimeError(f"No frame decoded: {path}")


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def encode_images(model, processor, device, image_rows: list[dict]) -> torch.Tensor:
    images = [load_first_frame(Path(row["path"])) for row in image_rows]
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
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
    model_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_name, use_fast=True)
    model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval()

    metrics = []
    rank_rows = []
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = smoke_video_ids(split)
        image_rows = [
            {
                "split": split,
                "video_id": video_id,
                "path": str(SMOKE_DIR / f"{split}_videos" / f"{video_id}.mp4"),
            }
            for video_id in video_ids
        ]
        image_features = encode_images(model, processor, device, image_rows)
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
            sim = text_features.numpy() @ image_features.numpy().T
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

