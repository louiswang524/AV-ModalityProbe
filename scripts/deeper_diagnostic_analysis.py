import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "results" / "deeper_diagnostics"
CAPTION_TYPES = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row: dict) -> tuple[str, str, str, str]:
    return (row["split"], row["caption_type"], row["video_id"], row["caption_index"])


def bootstrap_interval(values: list[float], seed: int = 7, samples: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = []
    for _ in range(samples):
        idx = rng.integers(0, len(arr), len(arr))
        means.append(float(arr[idx].mean()))
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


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
    clip = {key(r): int(r["rank"]) for r in load_rows(ROOT / "data" / "results" / "clip_visual_eval" / "ranks.csv")}
    clap = {key(r): int(r["rank"]) for r in load_rows(ROOT / "data" / "results" / "clap_audio_eval" / "ranks.csv")}
    wav_rows = load_rows(ROOT / "data" / "results" / "wav2clip_unified_eval" / "ranks.csv")
    wav_audio = {key(r): int(r["rank"]) for r in wav_rows if r["model"] == "Wav2CLIP audio"}

    rows = []
    for split in ["val", "test"]:
        for caption_type in CAPTION_TYPES:
            keys = sorted(k for k in clip if k[0] == split and k[1] == caption_type)
            clip_ranks = np.array([clip[k] for k in keys])
            clap_ranks = np.array([clap[k] for k in keys])
            wav_ranks = np.array([wav_audio[k] for k in keys])
            oracle_ranks = np.minimum(clip_ranks, clap_ranks)

            clip_top1 = clip_ranks <= 1
            clap_top1 = clap_ranks <= 1
            oracle_top1 = oracle_ranks <= 1
            clip_top5 = clip_ranks <= 5
            clap_top5 = clap_ranks <= 5
            oracle_top5 = oracle_ranks <= 5
            clap_better = clap_ranks < clip_ranks
            clip_better = clip_ranks < clap_ranks
            neither_top5 = ~(clip_top5 | clap_top5)

            row = {
                "split": split,
                "caption_type": caption_type,
                "queries": len(keys),
                "clip_r1": float(clip_top1.mean()),
                "clap_r1": float(clap_top1.mean()),
                "wav2clip_audio_r1": float((wav_ranks <= 1).mean()),
                "oracle_clip_clap_r1": float(oracle_top1.mean()),
                "oracle_clip_clap_r5": float(oracle_top5.mean()),
                "exclusive_clip_top1": float((clip_top1 & ~clap_top1).mean()),
                "exclusive_clap_top1": float((clap_top1 & ~clip_top1).mean()),
                "both_top1": float((clip_top1 & clap_top1).mean()),
                "neither_top5": float(neither_top5.mean()),
                "clap_better_than_clip": float(clap_better.mean()),
                "clip_better_than_clap": float(clip_better.mean()),
                "median_clip_rank": float(np.median(clip_ranks)),
                "median_clap_rank": float(np.median(clap_ranks)),
                "median_wav2clip_rank": float(np.median(wav_ranks)),
                "median_oracle_rank": float(np.median(oracle_ranks)),
            }
            low, high = bootstrap_interval(list(oracle_top1.astype(float)))
            row["oracle_r1_ci_low"] = low
            row["oracle_r1_ci_high"] = high
            rows.append(row)

    write_csv(OUT_DIR / "rank_complementarity.csv", rows)

    md = ["# Deeper Diagnostic Analysis\n"]
    md.append("## Rank Complementarity on the Test Split\n")
    md.append("| Query factor | CLIP R@1 | CLAP R@1 | Wav2CLIP audio R@1 | CLIP/CLAP oracle R@1 | Oracle R@5 | CLAP better than CLIP | Neither top-5 |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    label = {
        "audio_captions": "audio",
        "visual_captions": "visual",
        "audio_visual_captions": "audio-visual",
        "GPT_AV_captions": "GPT AV",
    }
    for row in rows:
        if row["split"] != "test":
            continue
        md.append(
            "| {label} | {clip} | {clap} | {wav} | {oracle} | {oracle5} | {clap_better} | {neither} |".format(
                label=label[row["caption_type"]],
                clip=fmt(row["clip_r1"]),
                clap=fmt(row["clap_r1"]),
                wav=fmt(row["wav2clip_audio_r1"]),
                oracle=fmt(row["oracle_clip_clap_r1"]),
                oracle5=fmt(row["oracle_clip_clap_r5"]),
                clap_better=fmt(row["clap_better_than_clip"]),
                neither=fmt(row["neither_top5"]),
            )
        )

    md.append("\n## Interpretation\n")
    md.append(
        "The oracle columns measure complementarity rather than deployable performance: a query is counted correct if either the CLIP visual branch or the CLAP audio branch ranks the target at the threshold. "
        "Audio captions have the largest CLAP-better-than-CLIP fraction, but a high neither-top-5 rate, showing that the main bottleneck is not simply fusion weight selection. "
        "Visual and audio-visual captions remain dominated by the visual branch, which explains why pooled audio-visual retrieval can look strong while audio grounding remains weak."
    )

    (OUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'rank_complementarity.csv'}")
    print(f"Wrote {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
