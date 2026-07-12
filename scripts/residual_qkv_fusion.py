import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qkv_av_fusion import (
    CACHE_DIR,
    CAPTION_FIELDS,
    OUT_DIR as QKV_OUT_DIR,
    FEATURE_VERSION,
    load_or_build_features,
    rank_targets,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "results" / "residual_qkv_fusion"
BASE_ALPHA = {
    "audio_captions": 0.05,
    "visual_captions": 0.85,
    "audio_visual_captions": 0.90,
    "GPT_AV_captions": 0.75,
}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def softmax_pool(values: torch.Tensor, mask: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    masked = values.masked_fill(~mask.unsqueeze(0), -1e4)
    vmax = masked.max(dim=-1, keepdim=True).values
    weights = torch.exp((masked - vmax) / tau).masked_fill(~mask.unsqueeze(0), 0.0)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return (weights * values.masked_fill(~mask.unsqueeze(0), 0.0)).sum(dim=-1)


def row_zscore(sim: torch.Tensor) -> torch.Tensor:
    mean = sim.mean(dim=1, keepdim=True)
    std = sim.std(dim=1, keepdim=True).clamp_min(1e-6)
    return (sim - mean) / std


class ResidualQKVFusion(nn.Module):
    def __init__(self, clip_dim: int, clap_dim: int, hidden_dim: int = 32, init_residual_scale: float = 0.05, alpha_delta: float = 0.15):
        super().__init__()
        text_dim = clip_dim + clap_dim
        self.alpha_delta = alpha_delta
        base = [BASE_ALPHA[name] for name in CAPTION_FIELDS]
        self.register_buffer("base_alpha_logit", torch.logit(torch.tensor(base, dtype=torch.float32)))
        self.alpha_head = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.query = nn.Linear(text_dim, hidden_dim)
        self.visual_key = nn.Linear(clip_dim, hidden_dim)
        self.audio_key = nn.Linear(clap_dim, hidden_dim)
        self.residual_scale_logit = nn.Parameter(torch.tensor(math.log(init_residual_scale / (1.0 - init_residual_scale))))

    def forward(
        self,
        clip_text: torch.Tensor,
        clap_text: torch.Tensor,
        video_clip: torch.Tensor,
        video_audio: torch.Tensor,
        audio_mask: torch.Tensor,
        caption_type_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text = torch.cat([clip_text, clap_text], dim=-1)
        alpha_delta = self.alpha_delta * torch.tanh(self.alpha_head(text)).squeeze(-1)
        alpha = torch.sigmoid(self.base_alpha_logit[caption_type_ids] + alpha_delta).unsqueeze(-1)

        clip_sim = row_zscore(clip_text @ video_clip.T)
        segment_sim = torch.einsum("qd,vsd->qvs", clap_text, video_audio)
        audio_sim = row_zscore(softmax_pool(segment_sim, audio_mask, tau=0.05))
        base = alpha * clip_sim + (1.0 - alpha) * audio_sim

        q = F.normalize(self.query(text), dim=-1)
        visual_key = F.normalize(self.visual_key(video_clip), dim=-1)
        audio_key = F.normalize(self.audio_key(video_audio), dim=-1)
        visual_resid = q @ visual_key.T
        audio_token_resid = torch.einsum("qd,vsd->qvs", q, audio_key)
        audio_resid = softmax_pool(audio_token_resid, audio_mask, tau=0.10)
        residual = alpha * row_zscore(visual_resid) + (1.0 - alpha) * row_zscore(audio_resid)
        residual_scale = torch.sigmoid(self.residual_scale_logit)
        return base + residual_scale * residual, alpha.squeeze(-1), residual_scale


def make_subset_query_dataset(split_data: dict, old_to_new: dict[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    clip_texts = []
    clap_texts = []
    targets = []
    type_ids = []
    for type_id, caption_type in enumerate(CAPTION_FIELDS):
        q = split_data["queries"][caption_type]
        keep = [idx for idx, target in enumerate(q["targets"].tolist()) if int(target) in old_to_new]
        keep_t = torch.tensor(keep, dtype=torch.long)
        clip_texts.append(q["clip_text"][keep_t])
        clap_texts.append(q["clap_text"][keep_t])
        targets.append(torch.tensor([old_to_new[int(q["targets"][idx])] for idx in keep], dtype=torch.long))
        type_ids.append(torch.full((len(keep),), type_id, dtype=torch.long))
    return torch.cat(clip_texts), torch.cat(clap_texts), torch.cat(targets), torch.cat(type_ids)


def subset_video_data(split_data: dict, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return split_data["video_clip"][indices], split_data["video_audio"][indices], split_data["audio_mask"][indices]


def eval_subset(
    model: ResidualQKVFusion,
    clip_text: torch.Tensor,
    clap_text: torch.Tensor,
    targets: torch.Tensor,
    video_clip: torch.Tensor,
    video_audio: torch.Tensor,
    audio_mask: torch.Tensor,
    caption_type_ids: torch.Tensor,
    device: str,
) -> tuple[float, float, float, float]:
    model.eval()
    batches = []
    alphas = []
    with torch.no_grad():
        for start in range(0, len(targets), 256):
            scores, alpha, residual_scale = model(
                clip_text[start : start + 256].to(device),
                clap_text[start : start + 256].to(device),
                    video_clip.to(device),
                    video_audio.to(device),
                    audio_mask.to(device),
                    caption_type_ids[start : start + 256].to(device),
                )
            batches.append(scores.cpu())
            alphas.append(alpha.cpu())
    scores_np = torch.cat(batches).numpy()
    ranks, _ = rank_targets(scores_np, targets.numpy())
    r1 = sum(rank <= 1 for rank in ranks) / len(ranks)
    r5 = sum(rank <= 5 for rank in ranks) / len(ranks)
    model.train()
    return r1, r5, float(torch.cat(alphas).mean()), float(residual_scale.detach().cpu())


def train_one_seed(cache: dict, seed: int, args: argparse.Namespace, device: str) -> tuple[ResidualQKVFusion, list[dict]]:
    set_seed(seed)
    val = cache["splits"]["val"]
    all_video_indices = torch.randperm(len(val["video_ids"]))
    calib_count = min(args.calib_videos, len(all_video_indices) // 2)
    calib_indices = all_video_indices[:calib_count].sort().values
    train_indices = all_video_indices[calib_count:].sort().values
    train_old_to_new = {int(old): new for new, old in enumerate(train_indices.tolist())}
    calib_old_to_new = {int(old): new for new, old in enumerate(calib_indices.tolist())}

    train_clip_text, train_clap_text, train_targets, train_type_ids = make_subset_query_dataset(val, train_old_to_new)
    calib_clip_text, calib_clap_text, calib_targets, calib_type_ids = make_subset_query_dataset(val, calib_old_to_new)
    train_video_clip, train_video_audio, train_audio_mask = subset_video_data(val, train_indices)
    calib_video_clip, calib_video_audio, calib_audio_mask = subset_video_data(val, calib_indices)

    model = ResidualQKVFusion(
        clip_dim=val["video_clip"].shape[-1],
        clap_dim=val["video_audio"].shape[-1],
        hidden_dim=args.hidden_dim,
        init_residual_scale=args.init_residual_scale,
        alpha_delta=args.alpha_delta,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    indices = torch.arange(len(train_targets))
    best_state = None
    best_key = None
    history = []

    train_clip_text = train_clip_text.to(device)
    train_clap_text = train_clap_text.to(device)
    train_targets = train_targets.to(device)
    train_type_ids = train_type_ids.to(device)
    train_video_clip = train_video_clip.to(device)
    train_video_audio = train_video_audio.to(device)
    train_audio_mask = train_audio_mask.to(device)

    for epoch in range(1, args.epochs + 1):
        perm = indices[torch.randperm(len(indices))]
        losses = []
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            scores, _, residual_scale = model(train_clip_text[idx], train_clap_text[idx], train_video_clip, train_video_audio, train_audio_mask, train_type_ids[idx])
            ce = F.cross_entropy(scores, train_targets[idx])
            reg = args.residual_reg * residual_scale.square()
            loss = ce + reg
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            train_r1, train_r5, train_alpha, scale = eval_subset(
                model,
                train_clip_text.detach().cpu(),
                train_clap_text.detach().cpu(),
                train_targets.detach().cpu(),
                train_video_clip.detach().cpu(),
                train_video_audio.detach().cpu(),
                train_audio_mask.detach().cpu(),
                train_type_ids.detach().cpu(),
                device,
            )
            calib_r1, calib_r5, calib_alpha, scale = eval_subset(
                model,
                calib_clip_text,
                calib_clap_text,
                calib_targets,
                calib_video_clip,
                calib_video_audio,
                calib_audio_mask,
                calib_type_ids,
                device,
            )
            key = (calib_r1, calib_r5, -abs(scale - args.init_residual_scale), -epoch)
            if best_key is None or key > best_key:
                best_key = key
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            history.append(
                {
                    "seed": seed,
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "train_r1": train_r1,
                    "train_r5": train_r5,
                    "calib_r1": calib_r1,
                    "calib_r5": calib_r5,
                    "mean_alpha": calib_alpha,
                    "residual_scale": scale,
                }
            )
            print(
                f"seed={seed} epoch={epoch} loss={np.mean(losses):.4f} train_r1={train_r1:.3f} "
                f"calib_r1={calib_r1:.3f} calib_r5={calib_r5:.3f} alpha={calib_alpha:.3f} scale={scale:.3f}"
            )
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def evaluate(model: ResidualQKVFusion, cache: dict, seed: int, device: str) -> tuple[list[dict], list[dict], list[dict]]:
    metrics = []
    rank_rows = []
    alpha_rows = []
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
            type_id = CAPTION_FIELDS.index(caption_type)
            q = split_data["queries"][caption_type]
            clip_text = q["clip_text"].to(device)
            clap_text = q["clap_text"].to(device)
            type_ids = torch.full((len(q["targets"]),), type_id, dtype=torch.long, device=device)
            targets = q["targets"].numpy()
            condition_scores = {}
            condition_alphas = {}
            with torch.no_grad():
                for condition, (c_video_clip, c_video_audio, c_audio_mask) in conditions.items():
                    batches = []
                    alphas = []
                    scales = []
                    for start in range(0, len(targets), 256):
                        scores, alpha, scale = model(
                            clip_text[start : start + 256],
                            clap_text[start : start + 256],
                            c_video_clip,
                            c_video_audio,
                            c_audio_mask,
                            type_ids[start : start + 256],
                        )
                        batches.append(scores.cpu())
                        alphas.append(alpha.cpu())
                        scales.append(float(scale.detach().cpu()))
                    condition_scores[condition] = torch.cat(batches).numpy()
                    condition_alphas[condition] = torch.cat(alphas).numpy()
                    alpha_rows.append(
                        {
                            "seed": seed,
                            "split": split,
                            "caption_type": caption_type,
                            "condition": condition,
                            "mean_alpha": float(condition_alphas[condition].mean()),
                            "std_alpha": float(condition_alphas[condition].std()),
                            "residual_scale": float(np.mean(scales)),
                        }
                    )
            _, original_top1 = rank_targets(condition_scores["original"], targets)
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
                            "alpha": float(condition_alphas[condition][query_idx]),
                        }
                    )
    return metrics, rank_rows, alpha_rows


def fmt(x: float) -> str:
    return f"{x:.3f}"


def write_summary(metrics: list[dict], history: list[dict], alpha_rows: list[dict], args: argparse.Namespace) -> None:
    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    md = ["# Residual QKV Fusion\n"]
    md.append(
        "A small query-conditioned fusion head keeps temporal CLIP+CLAP scoring as the base and adds a low-scale QKV residual. "
        "This tests whether transformer-style query conditioning can help without the full free-attention overfitting seen in EXP17.\n"
    )
    md.append("## Config\n")
    md.append(f"- Seeds: {', '.join(str(seed) for seed in args.seeds)}")
    md.append(f"- Epochs: {args.epochs}")
    md.append(f"- Hidden dim: {args.hidden_dim}")
    md.append(f"- Initial residual scale: {args.init_residual_scale}")
    md.append(f"- Max alpha-logit delta around temporal priors: {args.alpha_delta}")
    md.append(f"- Residual regularization: {args.residual_reg}")
    md.append(f"- Held-out validation videos: {args.calib_videos}")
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
    md.append("\n## Alpha / Residual Scale\n")
    md.append("| Seed | Split | Query factor | Condition | Mean alpha | Std alpha | Residual scale |")
    md.append("| ---: | --- | --- | --- | ---: | ---: | ---: |")
    for row in alpha_rows:
        if row["split"] == "test" and row["condition"] == "original":
            md.append(
                f"| {row['seed']} | {row['split']} | {label[row['caption_type']]} | {row['condition']} | "
                f"{fmt(row['mean_alpha'])} | {fmt(row['std_alpha'])} | {fmt(row['residual_scale'])} |"
            )
    md.append("\n## Training Trace\n")
    md.append("| Seed | Epoch | Loss | Train R@1 | Train R@5 | Calib R@1 | Calib R@5 | Mean alpha | Residual scale |")
    md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in history:
        md.append(
            f"| {row['seed']} | {row['epoch']} | {fmt(row['loss'])} | {fmt(row['train_r1'])} | "
            f"{fmt(row['train_r5'])} | {fmt(row['calib_r1'])} | {fmt(row['calib_r5'])} | "
            f"{fmt(row['mean_alpha'])} | {fmt(row['residual_scale'])} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--residual-reg", type=float, default=0.1)
    parser.add_argument("--init-residual-scale", type=float, default=0.05)
    parser.add_argument("--alpha-delta", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=2)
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
    all_alpha_rows = []
    for seed in args.seeds:
        model, history = train_one_seed(cache, seed, args, device)
        metrics, ranks, alpha_rows = evaluate(model, cache, seed, device)
        all_history.extend(history)
        all_metrics.extend(metrics)
        all_ranks.extend(ranks)
        all_alpha_rows.extend(alpha_rows)
        torch.save(model.state_dict(), OUT_DIR / f"residual_qkv_fusion_seed{seed}.pt")

    write_csv(OUT_DIR / "metrics.csv", all_metrics)
    write_csv(OUT_DIR / "ranks.csv", all_ranks)
    write_csv(OUT_DIR / "training_history.csv", all_history)
    write_csv(OUT_DIR / "alpha_summary.csv", all_alpha_rows)
    write_summary(all_metrics, all_history, all_alpha_rows, args)
    print(f"device={device}")
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
