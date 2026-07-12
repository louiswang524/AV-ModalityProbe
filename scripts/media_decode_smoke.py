import csv
import json
import zipfile
from pathlib import Path

import av


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "avcaps"
ARCHIVE_DIR = ROOT / "data" / "archives"
SMOKE_DIR = ROOT / "data" / "videos_smoke"
OUT_DIR = ROOT / "data" / "results" / "media_decode_smoke"


def smoke_ids(split: str, n: int = 10) -> list[str]:
    with (DATA_DIR / f"{split}_captions.json").open("r", encoding="utf-8") as f:
        return sorted(json.load(f))[:n]


def extract_smoke() -> list[tuple[str, str, Path]]:
    rows = []
    for split in ["val", "test"]:
        ids = smoke_ids(split)
        with zipfile.ZipFile(ARCHIVE_DIR / f"{split}_videos.zip") as zf:
            for video_id in ids:
                member = f"{split}_videos/{video_id}.mp4"
                out_path = SMOKE_DIR / member
                if not out_path.exists():
                    zf.extract(member, SMOKE_DIR)
                rows.append((split, video_id, out_path))
    return rows


def audit_video(path: Path) -> dict:
    result = {
        "decode_ok": False,
        "duration_sec": "",
        "video_streams": 0,
        "audio_streams": 0,
        "width": "",
        "height": "",
        "sample_frame_ok": False,
        "error": "",
    }
    try:
        with av.open(str(path)) as container:
            result["duration_sec"] = (
                float(container.duration / av.time_base) if container.duration else ""
            )
            video_streams = [s for s in container.streams if s.type == "video"]
            audio_streams = [s for s in container.streams if s.type == "audio"]
            result["video_streams"] = len(video_streams)
            result["audio_streams"] = len(audio_streams)
            if video_streams:
                result["width"] = video_streams[0].codec_context.width
                result["height"] = video_streams[0].codec_context.height
                for frame in container.decode(video=0):
                    image = frame.to_image()
                    result["sample_frame_ok"] = image.width > 0 and image.height > 0
                    break
            result["decode_ok"] = result["video_streams"] > 0 and result["sample_frame_ok"]
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, video_id, path in extract_smoke():
        audit = audit_video(path)
        rows.append(
            {
                "split": split,
                "video_id": video_id,
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "file_size": path.stat().st_size,
                **audit,
            }
        )

    out_path = OUT_DIR / "decode_smoke.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ok = sum(1 for row in rows if row["decode_ok"])
    audio = sum(1 for row in rows if int(row["audio_streams"]) > 0)
    print(f"Wrote {out_path}")
    print(f"decode_ok={ok}/{len(rows)} audio_streams={audio}/{len(rows)}")


if __name__ == "__main__":
    main()

