import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
ARCHIVE_DIR = ROOT / "data" / "archives"
OUT_DIR = ROOT / "data" / "videos_eval"


def split_ids(split: str) -> list[str]:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return sorted(json.load(f))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    extracted = 0
    skipped = 0
    for split in ["val", "test"]:
        ids = split_ids(split)
        with zipfile.ZipFile(ARCHIVE_DIR / f"{split}_videos.zip") as zf:
            for video_id in ids:
                member = f"{split}_videos/{video_id}.mp4"
                out_path = OUT_DIR / member
                if out_path.exists() and out_path.stat().st_size > 0:
                    skipped += 1
                    continue
                zf.extract(member, OUT_DIR)
                extracted += 1
    print(f"extracted={extracted} skipped={skipped} out_dir={OUT_DIR}")


if __name__ == "__main__":
    main()

