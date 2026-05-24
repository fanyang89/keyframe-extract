# key-frame-extract

Extract the top-N visually compelling frames from short videos.
This is not codec keyframe extraction; it ranks sampled frames by semantic highlight
potential, basic visual quality, and diversity.

## Setup

```bash
uv sync
```

The project defaults to PyTorch CPU wheels via uv’s explicit PyTorch index
configuration, which avoids downloading CUDA wheels by default.

## Usage

```bash
uv run keyframe-extract input.mp4 --top-n 5 --out outputs/demo
```

Useful options:

```bash
uv run keyframe-extract input.mp4 \
  --top-n 5 \
  --sample-interval 0.5 \
  --min-gap-sec 1.0 \
  --model openai/clip-vit-base-patch32 \
  --device auto \
  --out outputs/demo
```

Outputs:

- `top_01_12.40s.jpg`: ranked frame images
- `result.json`: timestamps, scores, and output paths
- `contact_sheet.jpg`: a quick preview grid

## How It Works

1. Sample frames by time interval.
2. Score image quality with sharpness, brightness, and contrast.
3. Score semantic highlight potential with CLIP image-text similarity.
4. Select top frames while penalizing visually similar or temporally close frames.

The first run downloads the configured Hugging Face model.

## Web App

A Streamlit frontend is included for interactive use:

```bash
uv run streamlit run web_app.py
```

Then open http://localhost:8501 in your browser.

Features:

- Drag-and-drop or click to upload a short video (≤ 1 GB, mp4/mov/avi/webm)
- Adjust **Top N**, **Sample interval**, and **Minimum gap** in the sidebar
- Click **Extract Keyframes** to run CLIP scoring and quality analysis
- Results are shown as a ranked image grid with timestamps and scores

The CLIP model is cached across extractions, so subsequent runs are faster.

## Development

```bash
uv run pytest
uv run ruff check
uv run keyframe-extract --help
```
