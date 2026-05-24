from __future__ import annotations

import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from keyframe_extract.models import ScoredFrame


def write_outputs(video_path: Path, frames: list[ScoredFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    result_frames = []
    image_paths: list[Path] = []
    for rank, frame in enumerate(frames, start=1):
        filename = f"top_{rank:02d}_{frame.timestamp_sec:.2f}s.jpg"
        output_path = out_dir / filename
        cv2.imwrite(str(output_path), frame.image_bgr)
        image_paths.append(output_path)
        result_frames.append(
            {
                "rank": rank,
                "timestamp_sec": round(frame.timestamp_sec, 3),
                "frame_index": frame.frame_index,
                "score": round(frame.score, 6),
                "semantic_score": round(frame.semantic_score, 6),
                "quality_score": round(frame.quality_score, 6),
                "path": filename,
            }
        )

    result = {
        "video": str(video_path),
        "top_n": len(frames),
        "frames": result_frames,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_contact_sheet(image_paths, out_dir / "contact_sheet.jpg")


def write_contact_sheet(image_paths: list[Path], output_path: Path) -> None:
    if not image_paths:
        return

    thumbnails: list[Image.Image] = []
    cell_width = 320
    cell_height = 220
    label_height = 28
    for index, image_path in enumerate(image_paths, start=1):
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((cell_width, cell_height - label_height))
        canvas = Image.new("RGB", (cell_width, cell_height), "white")
        x = (cell_width - image.width) // 2
        canvas.paste(image, (x, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, cell_height - label_height + 6), f"#{index} {image_path.name}", fill="black")
        thumbnails.append(canvas)

    columns = min(3, len(thumbnails))
    rows = (len(thumbnails) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    for index, thumbnail in enumerate(thumbnails):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        sheet.paste(thumbnail, (x, y))
    sheet.save(output_path, quality=90)
