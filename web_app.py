"""Streamlit web frontend for keyframe-extract."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import imagehash
import numpy as np
import streamlit as st
from PIL import Image

from keyframe_extract.scoring import DEFAULT_PROMPTS, ClipFrameScorer
from keyframe_extract.selection import select_top_frames
from keyframe_extract.video import sample_video

VALID_TYPES = {"video/mp4", "video/quicktime", "video/avi", "video/x-msvideo", "video/webm"}
MAX_SIZE_MB = 1024


@st.cache_resource(show_spinner="Loading CLIP model…")
def get_scorer(
    model_name: str = "openai/clip-vit-base-patch32", device: str = "auto"
) -> ClipFrameScorer:
    return ClipFrameScorer(model_name=model_name, device=device)


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    import cv2

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def _save_frames(selected: list, video_name: str) -> tuple[list[Path], Path]:
    """Save frames as JPEGs named by their perceptual hash."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("outputs") / "streamlit" / f"{Path(video_name).stem}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for rank, frame in enumerate(selected, start=1):
        pil = bgr_to_pil(frame.image_bgr)
        phash = str(imagehash.phash(pil))
        path = out_dir / f"{phash}_{rank:02d}.jpg"
        pil.save(path, "JPEG", quality=95)
        saved.append(path)
    return saved, out_dir


def main() -> None:
    st.set_page_config(page_title="Keyframe Extractor", page_icon="🎬", layout="wide")

    st.title("🎬 Keyframe Extractor")
    st.caption(
        "Extract top-N visually compelling frames from short videos using CLIP + quality scoring."
    )

    with st.sidebar:
        st.header("Settings")
        top_n = st.number_input("Top N frames", min_value=1, max_value=20, value=5, step=1)
        sample_interval = st.slider(
            "Sample interval (sec)", min_value=0.1, max_value=2.0, value=0.5, step=0.1
        )
        min_gap_sec = st.slider(
            "Minimum gap (sec)", min_value=0.0, max_value=5.0, value=1.0, step=0.5
        )
        model_name = st.text_input("CLIP model", value="openai/clip-vit-base-patch32")
        device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
        st.divider()
        st.markdown(
            f"""
            **Limits**
            - Max file size: **{MAX_SIZE_MB} MB**
            - Supported formats: mp4, mov, avi, webm
            """
        )

    uploaded = st.file_uploader(
        "Upload a short video",
        type=["mp4", "mov", "avi", "webm"],
        accept_multiple_files=False,
    )

    if uploaded is not None:
        size_mb = len(uploaded.getvalue()) / (1024 * 1024)
        if size_mb > MAX_SIZE_MB:
            st.error(f"File too large: {size_mb:.1f} MB > {MAX_SIZE_MB} MB limit.")
            st.stop()

        st.video(uploaded)
        st.write(f"📁 **{uploaded.name}** — {size_mb:.1f} MB")

        # Auto-extract on new upload; cache result so tweaking sidebar
        # params does not trigger a re-run.
        upload_key = f"{uploaded.name}:{uploaded.size}"
        is_new_upload = (
            "last_upload_key" not in st.session_state
            or st.session_state.last_upload_key != upload_key
        )

        if is_new_upload:
            st.session_state.last_upload_key = upload_key
            st.session_state.extracted = False

        reextract = st.button(
            "🔄 Re-extract with current settings",
            use_container_width=True,
            disabled=is_new_upload,
        )

        if is_new_upload or reextract:
            scorer = get_scorer(model_name=model_name, device=device)

            with st.spinner("Sampling and scoring frames… This may take a while."):
                tmp_path: Path | None = None
                try:
                    suffix = Path(uploaded.name).suffix or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded.getvalue())
                        tmp_path = Path(tmp.name)

                    samples = sample_video(tmp_path, sample_interval)
                    st.toast(f"Sampled {len(samples)} frames")

                    scored_frames = scorer.score(samples, DEFAULT_PROMPTS)
                    selected = select_top_frames(
                        scored_frames, top_n=top_n, min_gap_sec=min_gap_sec
                    )
                except Exception as exc:
                    st.error(f"Extraction failed: {exc}")
                    raise
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)

            # Auto-save to disk using phash as filename
            saved_paths, out_dir = _save_frames(selected, uploaded.name)
            st.session_state.selected_frames = selected
            st.session_state.saved_paths = saved_paths
            st.session_state.out_dir = out_dir
            st.session_state.extracted = True
            st.rerun()

        if st.session_state.get("extracted"):
            selected = st.session_state.selected_frames
            out_dir = st.session_state.out_dir
            st.success(f"Extracted {len(selected)} keyframes!")
            st.info(f"💾 Saved to: `{out_dir}`")

            cols = st.columns(3)
            for idx, frame in enumerate(selected, start=1):
                pil_image = bgr_to_pil(frame.image_bgr)
                with cols[(idx - 1) % 3]:
                    st.image(
                        pil_image,
                        use_container_width=True,
                        caption=(
                            f"#{idx}  {frame.timestamp_sec:.2f}s  |  "
                            f"Score: {frame.score:.3f}  "
                            f"(semantic {frame.semantic_score:.3f}, "
                            f"quality {frame.quality_score:.3f})"
                        ),
                    )


if __name__ == "__main__":
    main()
