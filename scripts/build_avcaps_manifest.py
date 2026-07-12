import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
OUT_DIR = ROOT / "data" / "manifests"


CAPTION_FIELDS = [
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    split_summary = []

    for split in ["train", "val", "test"]:
        path = DATA_DIR / f"{split}_captions.json"
        with path.open("r", encoding="utf-8") as f:
            records = json.load(f)

        counts = {field: 0 for field in CAPTION_FIELDS}
        empty = {field: 0 for field in CAPTION_FIELDS}

        for video_id, item in records.items():
            for field in CAPTION_FIELDS:
                captions = item.get(field, []) or []
                counts[field] += len(captions)
                if not captions:
                    empty[field] += 1
                for idx, caption in enumerate(captions):
                    rows.append(
                        {
                            "split": split,
                            "video_id": video_id,
                            "caption_type": field,
                            "caption_index": idx,
                            "caption": " ".join(str(caption).split()),
                        }
                    )

        split_summary.append(
            {
                "split": split,
                "videos": len(records),
                **{f"{field}_count": counts[field] for field in CAPTION_FIELDS},
                **{f"{field}_empty_videos": empty[field] for field in CAPTION_FIELDS},
            }
        )

    manifest_path = OUT_DIR / "avcaps_caption_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "video_id", "caption_type", "caption_index", "caption"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = OUT_DIR / "avcaps_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(split_summary[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(split_summary)

    print(f"Wrote {manifest_path} ({len(rows)} caption rows)")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

