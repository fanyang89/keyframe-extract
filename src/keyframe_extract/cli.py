from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from keyframe_extract.scoring import DEFAULT_PROMPTS, ClipFrameScorer
from keyframe_extract.selection import select_top_frames
from keyframe_extract.video import sample_video

app = typer.Typer(help="Extract top-N visually compelling frames from short videos.")


@app.command()
def main(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    top_n: Annotated[int, typer.Option("--top-n", min=1, help="Number of frames to output.")] = 5,
    out: Annotated[Path, typer.Option("--out", help="Output directory.")] = Path("outputs/run"),
    sample_interval: Annotated[
        float,
        typer.Option("--sample-interval", min=0.1, help="Seconds between sampled frames."),
    ] = 0.5,
    min_gap_sec: Annotated[
        float,
        typer.Option("--min-gap-sec", min=0.0, help="Minimum time gap among selected frames."),
    ] = 1.0,
    model: Annotated[
        str,
        typer.Option("--model", help="Hugging Face CLIP-compatible model name."),
    ] = "openai/clip-vit-base-patch32",
    device: Annotated[
        str,
        typer.Option("--device", help="auto, cpu, cuda, or another torch device."),
    ] = "auto",
    prompt: Annotated[
        list[str] | None,
        typer.Option("--prompt", help="Highlight prompt. Can be passed multiple times."),
    ] = None,
) -> None:
    prompts = prompt or DEFAULT_PROMPTS
    typer.echo(f"Sampling video: {video}")
    samples = sample_video(video, sample_interval)
    typer.echo(f"Sampled {len(samples)} frames")

    typer.echo(f"Scoring with model: {model}")
    scorer = ClipFrameScorer(model_name=model, device=device)
    scored_frames = scorer.score(samples, prompts)

    selected = select_top_frames(scored_frames, top_n=top_n, min_gap_sec=min_gap_sec)

    from keyframe_extract.output import write_outputs

    write_outputs(video_path=video, frames=selected, out_dir=out)
    typer.echo(f"Wrote {len(selected)} frames to: {out}")


if __name__ == "__main__":
    app()
