"""CI-safe smoke test for the audit-clean demo video/GIF renderer."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from sim.render_demo_clips import render_occlusion_race


def test_demo_renderer_smoke(tmp_path: Path) -> None:
    """Render an 8-frame occlusion race GIF using real VFT + WFST with 0 stalls."""
    gif_dir = tmp_path / "gifs"
    mp4_dir = tmp_path / "mp4s"

    meta = render_occlusion_race(
        out_gif_dir=gif_dir,
        out_mp4_dir=mp4_dir,
        max_frames=8,
        save_mp4=False,
    )

    assert meta.wfst_stalls == 0
    assert meta.n_frames == 8
    assert meta.gif_path is not None and meta.gif_path.exists()
    assert meta.gif_path.stat().st_size > 10 * 1024

    with Image.open(meta.gif_path) as im:
        assert getattr(im, "n_frames", 1) == 8
