"""SymbiYosys (sby + z3) formal verification pytest wrapper for Stage 3 RTL."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FORMAL_DIR = REPO_ROOT / "rtl" / "formal"
BUILD_FORMAL = REPO_ROOT / "build" / "formal"


def _run_or_check_sby(name: str, tasks: tuple[str, ...]) -> None:
    # Reuse PASS markers created by the preceding CI formal step to avoid 2x runtime
    if all((BUILD_FORMAL / f"{name}_{t}" / "PASS").exists() for t in tasks):
        return

    if shutil.which("sby") is None:
        pytest.skip("SymbiYosys (sby) not installed in this environment")

    sby_file = FORMAL_DIR / f"{name}.sby"
    assert sby_file.exists(), f"Missing SBY spec: {sby_file}"

    BUILD_FORMAL.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["sby", "-f", "--prefix", str(BUILD_FORMAL / name), str(sby_file)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"sby failed for {name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_formal_token_ring_buf() -> None:
    _run_or_check_sby("token_ring_buf", ("prove", "cover"))


def test_formal_wfst_parser() -> None:
    _run_or_check_sby("wfst_parser", ("prove", "cover"))


def test_formal_iris_stage3_top() -> None:
    _run_or_check_sby("iris_stage3_top", ("prove", "cover"))
