"""CI-safe smoke test for the audit-clean demo video/GIF renderer."""

from __future__ import annotations

import ast
from pathlib import Path

from PIL import Image

from sim.render_demo_clips import render_occlusion_race


def test_occlusion_panel4_row_label_alignment() -> None:
    """Guard against swapped Panel 4 y-axis labels (top=IRIS-NS, bottom=RNN)."""
    src_path = Path(__file__).resolve().parent.parent / "sim" / "render_demo_clips.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))

    rows_node: ast.List | None = None
    has_dynamic_yticks = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "rows" and isinstance(node.value, ast.List):
                    rows_node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "set_yticks"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "ax_race"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.ListComp)
            ):
                comp_src = ast.get_source_segment(src, node.args[0])
                has_dynamic_yticks = comp_src == "[r[0] for r in rows]"

    assert rows_node is not None and len(rows_node.elts) == 3
    first = rows_node.elts[0]
    last = rows_node.elts[-1]
    assert isinstance(first, ast.Tuple) and isinstance(last, ast.Tuple)
    assert isinstance(first.elts[0], ast.Constant) and first.elts[0].value == 2.0
    assert isinstance(first.elts[2], ast.Constant) and "IRIS-NS" in str(first.elts[2].value)
    assert isinstance(last.elts[0], ast.Constant) and last.elts[0].value == 0.0
    assert isinstance(last.elts[2], ast.Constant) and "RNN" in str(last.elts[2].value)
    assert has_dynamic_yticks, "ax_race.set_yticks must use [r[0] for r in rows]"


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
