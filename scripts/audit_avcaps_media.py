import csv
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
ARCHIVE_DIR = ROOT / "data" / "archives"
OUT_DIR = ROOT / "data" / "manifests"


def load_caption_ids(split: str) -> set[str]:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return set(json.load(f).keys())


def inspect_archive(split: str) -> tuple[list[dict], dict]:
    archive = ARCHIVE_DIR / f"{split}_videos.zip"
    caption_ids = load_caption_ids(split)

    rows = []
    with zipfile.ZipFile(archive) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        for info in infos:
            stem = Path(info.filename).stem
            rows.append(
                {
                    "split": split,
                    "video_id": stem,
                    "archive_path": str(archive.relative_to(ROOT)).replace("\\", "/"),
                    "zip_member": info.filename,
                    "file_size": info.file_size,
                    "compressed_size": info.compress_size,
                    "matches_caption_id": stem in caption_ids,
                    "extension": Path(info.filename).suffix.lower(),
                }
            )

    media_ids = {row["video_id"] for row in rows}
    summary = {
        "split": split,
        "caption_ids": len(caption_ids),
        "media_files": len(rows),
        "matching_ids": len(caption_ids & media_ids),
        "missing_media": len(caption_ids - media_ids),
        "extra_media": len(media_ids - caption_ids),
        "non_mp4_files": sum(1 for row in rows if row["extension"] != ".mp4"),
        "total_uncompressed_bytes": sum(int(row["file_size"]) for row in rows),
    }
    return rows, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summaries = []
    for split in ["val", "test"]:
        rows, summary = inspect_archive(split)
        all_rows.extend(rows)
        summaries.append(summary)

    manifest_path = OUT_DIR / "avcaps_media_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "video_id",
                "archive_path",
                "zip_member",
                "file_size",
                "compressed_size",
                "matches_caption_id",
                "extension",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    summary_path = OUT_DIR / "avcaps_media_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Wrote {manifest_path} ({len(all_rows)} media rows)")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

