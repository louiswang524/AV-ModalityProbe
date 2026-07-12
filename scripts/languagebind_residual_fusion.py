import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from languagebind_eval import (
    ALPHAS as LB_ALPHAS,
    CACHE_DIR as LB_CACHE_DIR,
    CLIP_TYPE,
    DATA_DIR,
    OUT_DIR as LB_OUT_DIR,
    ROOT,
    VIDEO_DIR,
    encode_language,
    encode_media,
    ensure_audio_wavs,
    force_eager_attention,
    normalize,
    patch_clip_tuple_image_size,
    row_zscore,
)
from languagebind import LanguageBind, LanguageBindImageTokenizer, transform_dict
from qkv_av_fusion import CAPTION_FIELDS, load_or_build_features, rank_targets
from residual_qkv_fusion import BASE_ALPHA, ResidualQKVFusion, softmax_pool


OUT_DIR = ROOT / "data" / "results" / "languagebind_residual_fusion"
SCORE_CACHE = OUT_DIR / "languagebind_scores.npz"
PARTIAL_SCORE_DIR = OUT_DIR / "languagebind_score_parts"
RQKV_DIR = ROOT / "data" / "results" / "residual_qkv_fusion"

BLEND_WEIGHTS = [round(float(x), 2) for x in np.linspace(0.0, 1.0, 11)]


def load_records(split: str) -> dict:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(split: str, caption_type: str, method: str, ranks: list[int], candidate_count: int, **extra) -> dict:
    r1 = [1.0 if rank <= 1 else 0.0 for rank in ranks]
    r5 = [1.0 if rank <= 5 else 0.0 for rank in ranks]
    mrr = [1.0 / rank for rank in ranks]
    return {
        "split": split,
        "caption_type": caption_type,
        "method": method,
        "queries": len(ranks),
        "candidate_videos": candidate_count,
        "recall_at_1": sum(r1) / len(r1),
        "recall_at_5": sum(r5) / len(r5),
        "mrr": sum(mrr) / len(mrr),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        **extra,
    }


def metric_key(ranks: list[int]) -> tuple[float, float, float]:
    return (
        sum(rank <= 1 for rank in ranks) / len(ranks),
        sum(rank <= 5 for rank in ranks) / len(ranks),
        sum(1.0 / rank for rank in ranks) / len(ranks),
    )


def collect_queries(records: dict, video_ids: list[str], caption_type: str) -> tuple[list[dict], list[int]]:
    id_to_idx = {video_id: idx for idx, video_id in enumerate(video_ids)}
    queries = []
    targets = []
    for video_id in video_ids:
        for idx, caption in enumerate(records[video_id].get(caption_type, []) or []):
            queries.append({"video_id": video_id, "caption_index": idx, "caption": normalize(caption)})
            targets.append(id_to_idx[video_id])
    return queries, targets


def build_languagebind_scores(args: argparse.Namespace) -> dict:
    if SCORE_CACHE.exists() and not args.refresh_languagebind:
        loaded = np.load(SCORE_CACHE, allow_pickle=True)
        out = {"meta": json.loads(str(loaded["meta"]))}
        for split in ["val", "test"]:
            out[split] = {}
            for caption_type in CAPTION_FIELDS:
                prefix = f"{split}/{caption_type}"
                out[split][caption_type] = {
                    "targets": loaded[f"{prefix}/targets"],
                    "video_z": loaded[f"{prefix}/video_z"],
                    "audio_z": loaded[f"{prefix}/audio_z"],
                }
        return out

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    patch_clip_tuple_image_size()
    device = torch.device(args.languagebind_device)
    if args.trust_torch_load:
        import transformers.modeling_utils

        transformers.modeling_utils.check_torch_load_is_safe = lambda: None

    print(f"loading LanguageBind on {device}", flush=True)
    model = LanguageBind(clip_type=CLIP_TYPE, use_temp=args.use_temp, cache_dir=args.cache_dir)
    force_eager_attention(model)
    model = model.to(device)
    model.eval()
    tokenizer = LanguageBindImageTokenizer.from_pretrained(
        "LanguageBind/LanguageBind_Image",
        cache_dir=str(Path(args.cache_dir) / "tokenizer_cache_dir"),
    )
    processors = {name: transform_dict[name](model.modality_config[name]) for name in CLIP_TYPE}

    scores = {"meta": {"seed": args.seed, "clip_type": CLIP_TYPE}}
    for split in ["val", "test"]:
        records = load_records(split)
        video_ids = sorted(records)
        paths = [VIDEO_DIR / f"{split}_videos" / f"{video_id}.mp4" for video_id in video_ids]
        scores[split] = {}
        split_done = all((PARTIAL_SCORE_DIR / f"{split}_{caption_type}.npz").exists() for caption_type in CAPTION_FIELDS)
        if split_done and not args.refresh_languagebind:
            for caption_type in CAPTION_FIELDS:
                part = np.load(PARTIAL_SCORE_DIR / f"{split}_{caption_type}.npz")
                scores[split][caption_type] = {
                    "targets": part["targets"],
                    "video_z": part["video_z"],
                    "audio_z": part["audio_z"],
                }
            continue

        video_embeds = encode_media(model, processors["video"], "video", paths, device, args.media_batch_size)
        audio_paths = ensure_audio_wavs(split, video_ids, paths)
        audio_embeds = encode_media(model, processors["audio"], "audio", audio_paths, device, args.media_batch_size)
        for caption_type in CAPTION_FIELDS:
            part_path = PARTIAL_SCORE_DIR / f"{split}_{caption_type}.npz"
            if part_path.exists() and not args.refresh_languagebind:
                part = np.load(part_path)
                scores[split][caption_type] = {
                    "targets": part["targets"],
                    "video_z": part["video_z"],
                    "audio_z": part["audio_z"],
                }
                continue
            print(f"encoding LanguageBind text scores: {split} {caption_type}", flush=True)
            queries, targets = collect_queries(records, video_ids, caption_type)
            text_embeds = encode_language(model, tokenizer, [q["caption"] for q in queries], device, args.text_batch_size)
            video_z = row_zscore(text_embeds.numpy() @ video_embeds.numpy().T).astype("float32")
            audio_z = row_zscore(text_embeds.numpy() @ audio_embeds.numpy().T).astype("float32")
            targets_np = np.asarray(targets, dtype=np.int64)
            scores[split][caption_type] = {"targets": targets_np, "video_z": video_z, "audio_z": audio_z}
            PARTIAL_SCORE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(part_path, targets=targets_np, video_z=video_z, audio_z=audio_z)
            print(f"saved {part_path}", flush=True)

    save_payload = {"meta": np.asarray(json.dumps({"seed": args.seed, "clip_type": CLIP_TYPE}))}
    for split in ["val", "test"]:
        for caption_type in CAPTION_FIELDS:
            prefix = f"{split}/{caption_type}"
            save_payload[f"{prefix}/targets"] = scores[split][caption_type]["targets"]
            save_payload[f"{prefix}/video_z"] = scores[split][caption_type]["video_z"]
            save_payload[f"{prefix}/audio_z"] = scores[split][caption_type]["audio_z"]
    SCORE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORE_CACHE, **save_payload)
    return scores


def temporal_scores(cache: dict, split: str, caption_type: str) -> np.ndarray:
    split_data = cache["splits"][split]
    type_id = CAPTION_FIELDS.index(caption_type)
    alpha = BASE_ALPHA[caption_type]
    q = split_data["queries"][caption_type]
    clip_sim = q["clip_text"] @ split_data["video_clip"].T
    segment_sim = torch.einsum("qd,vsd->qvs", q["clap_text"], split_data["video_audio"])
    audio_sim = softmax_pool(segment_sim, split_data["audio_mask"], tau=0.05)
    clip_z = torch.from_numpy(row_zscore(clip_sim.numpy()))
    audio_z = torch.from_numpy(row_zscore(audio_sim.numpy()))
    _ = type_id
    return (alpha * clip_z + (1.0 - alpha) * audio_z).numpy().astype("float32")


def load_residual_models(cache: dict, device: str) -> list[ResidualQKVFusion]:
    models = []
    val = cache["splits"]["val"]
    for path in sorted(RQKV_DIR.glob("residual_qkv_fusion_seed*.pt")):
        model = ResidualQKVFusion(
            clip_dim=val["video_clip"].shape[-1],
            clap_dim=val["video_audio"].shape[-1],
            hidden_dim=32,
            init_residual_scale=0.05,
            alpha_delta=0.15,
        ).to(device)
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    if not models:
        raise FileNotFoundError(f"No residual QKV checkpoints found in {RQKV_DIR}")
    return models


def residual_scores(models: list[ResidualQKVFusion], cache: dict, split: str, caption_type: str, device: str) -> np.ndarray:
    split_data = cache["splits"][split]
    q = split_data["queries"][caption_type]
    type_id = CAPTION_FIELDS.index(caption_type)
    type_ids = torch.full((len(q["targets"]),), type_id, dtype=torch.long, device=device)
    video_clip = split_data["video_clip"].to(device)
    video_audio = split_data["video_audio"].to(device)
    audio_mask = split_data["audio_mask"].to(device)
    clip_text = q["clip_text"].to(device)
    clap_text = q["clap_text"].to(device)
    seed_scores = []
    with torch.no_grad():
        for model in models:
            batches = []
            for start in range(0, len(q["targets"]), 256):
                scores, _, _ = model(
                    clip_text[start : start + 256],
                    clap_text[start : start + 256],
                    video_clip,
                    video_audio,
                    audio_mask,
                    type_ids[start : start + 256],
                )
                batches.append(scores.cpu())
            seed_scores.append(torch.cat(batches).numpy())
    return np.mean(seed_scores, axis=0).astype("float32")


def best_languagebind_score(lb: dict, split: str, caption_type: str, alpha: float) -> np.ndarray:
    item = lb[split][caption_type]
    return alpha * item["video_z"] + (1.0 - alpha) * item["audio_z"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--languagebind-device", default="cpu")
    parser.add_argument("--model-device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--media-batch-size", type=int, default=1)
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--cache-dir", default=str(LB_CACHE_DIR))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--use-temp", action="store_true")
    parser.add_argument("--trust-torch-load", action="store_true")
    parser.add_argument("--refresh-languagebind", action="store_true")
    parser.add_argument("--refresh-base-cache", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lb = build_languagebind_scores(args)
    cache = load_or_build_features(args.model_device, refresh_cache=args.refresh_base_cache)
    rqkv_models = load_residual_models(cache, args.model_device)

    metrics = []
    selection_rows = []
    rank_rows = []
    for caption_type in CAPTION_FIELDS:
        targets_val = lb["val"][caption_type]["targets"]
        targets_test = lb["test"][caption_type]["targets"]
        candidate_count = lb["test"][caption_type]["video_z"].shape[1]

        bases = {
            "temporal": {
                "val": temporal_scores(cache, "val", caption_type),
                "test": temporal_scores(cache, "test", caption_type),
            },
            "residual_qkv_ensemble": {
                "val": residual_scores(rqkv_models, cache, "val", caption_type, args.model_device),
                "test": residual_scores(rqkv_models, cache, "test", caption_type, args.model_device),
            },
        }

        for base_name, base_scores in bases.items():
            val_base_z = row_zscore(base_scores["val"])
            test_base_z = row_zscore(base_scores["test"])
            best = None
            for lb_alpha in LB_ALPHAS:
                val_lb = best_languagebind_score(lb, "val", caption_type, lb_alpha)
                for gamma in BLEND_WEIGHTS:
                    fused = (1.0 - gamma) * val_base_z + gamma * val_lb
                    ranks, _ = rank_targets(fused, targets_val)
                    key = (*metric_key(ranks), -gamma)
                    if best is None or key > best["key"]:
                        best = {
                            "key": key,
                            "caption_type": caption_type,
                            "base": base_name,
                            "languagebind_video_weight": lb_alpha,
                            "languagebind_blend": gamma,
                        }
            lb_test = best_languagebind_score(lb, "test", caption_type, best["languagebind_video_weight"])
            fused_test = (1.0 - best["languagebind_blend"]) * test_base_z + best["languagebind_blend"] * lb_test
            ranks, top1 = rank_targets(fused_test, targets_test)
            selection_rows.append({k: v for k, v in best.items() if k != "key"})
            metrics.append(
                summarize(
                    "test",
                    caption_type,
                    f"{base_name}+LanguageBind",
                    ranks,
                    candidate_count,
                    base=base_name,
                    languagebind_video_weight=best["languagebind_video_weight"],
                    languagebind_blend=best["languagebind_blend"],
                )
            )
            q_meta = cache["splits"]["test"]["queries"][caption_type]["metadata"]
            video_ids = cache["splits"]["test"]["video_ids"]
            for idx, rank in enumerate(ranks):
                rank_rows.append(
                    {
                        "caption_type": caption_type,
                        "base": base_name,
                        "languagebind_video_weight": best["languagebind_video_weight"],
                        "languagebind_blend": best["languagebind_blend"],
                        "video_id": q_meta[idx]["video_id"],
                        "caption_index": q_meta[idx]["caption_index"],
                        "rank": rank,
                        "top1_video_id": video_ids[top1[idx]],
                    }
                )

        # Context rows for LanguageBind-only best by validation.
        best_lb = None
        for lb_alpha in LB_ALPHAS:
            ranks, _ = rank_targets(best_languagebind_score(lb, "val", caption_type, lb_alpha), targets_val)
            key = (*metric_key(ranks), -abs(lb_alpha - 0.5))
            if best_lb is None or key > best_lb["key"]:
                best_lb = {"key": key, "alpha": lb_alpha}
        ranks, _ = rank_targets(best_languagebind_score(lb, "test", caption_type, best_lb["alpha"]), targets_test)
        metrics.append(
            summarize(
                "test",
                caption_type,
                "LanguageBind-only",
                ranks,
                candidate_count,
                base="",
                languagebind_video_weight=best_lb["alpha"],
                languagebind_blend=1.0,
            )
        )

    write_csv(OUT_DIR / "metrics.csv", metrics)
    write_csv(OUT_DIR / "selected_params.csv", selection_rows)
    write_csv(OUT_DIR / "ranks.csv", rank_rows)
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'selected_params.csv'}")


if __name__ == "__main__":
    main()
