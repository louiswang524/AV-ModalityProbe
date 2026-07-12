import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import av
import soundfile as sf
from languagebind import (
    LanguageBind,
    LanguageBindImageTokenizer,
    to_device,
    transform_dict,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
VIDEO_DIR = ROOT / "data" / "videos_eval"
OUT_DIR = ROOT / "data" / "results" / "languagebind_eval"
CACHE_DIR = ROOT / "data" / "cache" / "languagebind"
AUDIO_CACHE_DIR = ROOT / "data" / "cache" / "languagebind_audio_wav"

CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]

CLIP_TYPE = {
    "video": "LanguageBind_Video_FT",
    "audio": "LanguageBind_Audio_FT",
}

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TARGET_AUDIO_RATE = 48_000


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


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
        "alpha_languagebind_video": alpha,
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


def encode_language(model, tokenizer, texts: list[str], device: torch.device, batch_size: int) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tokens = tokenizer(
            batch,
            max_length=77,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        tokens = to_device(tokens, device)
        with torch.no_grad():
            feats = model({"language": tokens})["language"]
        batches.append(l2_normalize(feats.detach().cpu()))
    return torch.cat(batches, dim=0)


def encode_media(model, processor, modality: str, paths: list[Path], device: torch.device, batch_size: int) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        batch_paths = [str(path) for path in paths[start : start + batch_size]]
        inputs = processor(batch_paths)
        inputs = to_device(inputs, device)
        with torch.no_grad():
            feats = model({modality: inputs})[modality]
        batches.append(l2_normalize(feats.detach().cpu()))
        print(f"encoded {modality} {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(batches, dim=0)


def extract_wav(video_path: Path, wav_path: Path) -> Path:
    if wav_path.exists() and wav_path.stat().st_size > 0:
        return wav_path
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    with av.open(str(video_path)) as container:
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream: {video_path}")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_AUDIO_RATE)
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                samples.append(out_frame.to_ndarray().reshape(-1).astype("float32"))
    if not samples:
        raise RuntimeError(f"No decoded audio: {video_path}")
    audio = np.concatenate(samples)
    sf.write(str(wav_path), audio, TARGET_AUDIO_RATE)
    return wav_path


def ensure_audio_wavs(split: str, video_ids: list[str], paths: list[Path]) -> list[Path]:
    wav_paths = []
    for idx, (video_id, video_path) in enumerate(zip(video_ids, paths), start=1):
        wav_path = AUDIO_CACHE_DIR / f"{split}_videos" / f"{video_id}.wav"
        wav_paths.append(extract_wav(video_path, wav_path))
        print(f"prepared audio wav {idx}/{len(paths)}", flush=True)
    return wav_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--media-batch-size", type=int, default=1)
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--use-temp", action="store_true", help="Use LanguageBind modality temperature scales.")
    parser.add_argument(
        "--trust-torch-load",
        action="store_true",
        help="Allow official LanguageBind .bin checkpoint loading on torch<2.6.",
    )
    return parser.parse_args()


def force_eager_attention(module: torch.nn.Module) -> None:
    for submodule in module.modules():
        config = getattr(submodule, "config", None)
        if config is not None and hasattr(config, "_attn_implementation"):
            config._attn_implementation = "eager"


def patch_clip_tuple_image_size() -> None:
    from transformers.models.clip.modeling_clip import CLIPVisionEmbeddings

    def forward(self, pixel_values: torch.FloatTensor, interpolate_pos_encoding=False) -> torch.Tensor:
        batch_size, _, height, width = pixel_values.shape
        if isinstance(self.image_size, (list, tuple)):
            expected_height, expected_width = self.image_size
        else:
            expected_height = expected_width = self.image_size
        if not interpolate_pos_encoding and (height != expected_height or width != expected_width):
            raise ValueError(
                f"Input image size ({height}*{width}) doesn't match model ({expected_height}*{expected_width})."
            )
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        if interpolate_pos_encoding:
            embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)
        else:
            embeddings = embeddings + self.position_embedding(self.position_ids)
        return embeddings

    CLIPVisionEmbeddings.forward = forward


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    patch_clip_tuple_image_size()
    device = torch.device(args.device)
    out_dir = OUT_DIR if not args.limit else ROOT / "data" / "results" / "languagebind_eval_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"loading LanguageBind on {device}", flush=True)
    if args.trust_torch_load:
        import transformers.modeling_utils

        transformers.modeling_utils.check_torch_load_is_safe = lambda: None
    model = LanguageBind(clip_type=CLIP_TYPE, use_temp=args.use_temp, cache_dir=args.cache_dir)
    force_eager_attention(model)
    model = model.to(device)
    model.eval()

    tokenizer = LanguageBindImageTokenizer.from_pretrained(
        "LanguageBind/LanguageBind_Image",
        cache_dir=str(Path(args.cache_dir) / "tokenizer_cache_dir"),
    )
    processors = {name: transform_dict[name](model.modality_config[name]) for name in CLIP_TYPE}

    metrics = []
    rank_rows = []
    for split in args.splits:
        records = load_records(split)
        video_ids = sorted(records)
        if args.limit:
            video_ids = video_ids[: args.limit]
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}

        video_embeds = encode_media(model, processors["video"], "video", paths, device, args.media_batch_size)
        audio_paths = ensure_audio_wavs(split, video_ids, paths)
        audio_embeds = encode_media(model, processors["audio"], "audio", audio_paths, device, args.media_batch_size)

        for caption_type in CAPTION_FIELDS:
            queries = []
            targets = []
            for video_id in video_ids:
                for idx, caption in enumerate(records[video_id].get(caption_type, []) or []):
                    queries.append({"video_id": video_id, "caption_index": idx, "caption": normalize(caption)})
                    targets.append(id_to_idx[video_id])

            text_embeds = encode_language(
                model,
                tokenizer,
                [query["caption"] for query in queries],
                device,
                args.text_batch_size,
            )
            video_sim = text_embeds.numpy() @ video_embeds.numpy().T
            audio_sim = text_embeds.numpy() @ audio_embeds.numpy().T

            for model_name, alpha, sim in [
                ("LanguageBind video", "1.0", video_sim),
                ("LanguageBind audio", "0.0", audio_sim),
            ]:
                ranks = rank_targets(sim, targets)
                metrics.append(summarize(split, caption_type, model_name, alpha, len(video_ids), ranks))
                for query, rank in zip(queries, ranks):
                    rank_rows.append(
                        {
                            "split": split,
                            "caption_type": caption_type,
                            "model": model_name,
                            "alpha_languagebind_video": alpha,
                            "video_id": query["video_id"],
                            "caption_index": query["caption_index"],
                            "rank": rank,
                        }
                    )

            video_z = row_zscore(video_sim)
            audio_z = row_zscore(audio_sim)
            for alpha in ALPHAS:
                fused = alpha * video_z + (1.0 - alpha) * audio_z
                ranks = rank_targets(fused, targets)
                metrics.append(summarize(split, caption_type, "LanguageBind video+audio", f"{alpha:.2f}", len(video_ids), ranks))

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

    print(f"Wrote {metrics_path}")
    print(f"Wrote {ranks_path}")


if __name__ == "__main__":
    main()
