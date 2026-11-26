"""End-to-end smoke runs of both runners on the bundled dev sample (``--dev-config``).

They catch wiring errors between the runners, the shared policy builder and the model
functions, which the unit tests (all on ``src``) do not exercise. Skip with ``-m "not smoke"``.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = ROOT / "data" / "output" / "output_test_hazard_timesteps" / "ema_exports" / "spatial_traces"

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not (ROOT / "data" / "test_samples" / "test_hazard_timesteps").exists(),
                       reason="dev sample data not available"),
]


def _run(script, *args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    before = set(TRACE_DIR.glob("*")) if TRACE_DIR.exists() else set()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "book" / script), "--dev-config", "--scenarios", "1",
         "--max-l1-files", "1", "--max-l2-files", "0", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
    )
    new = sorted(set(TRACE_DIR.glob("*")) - before)
    names = [p.name for p in new]
    for p in new:
        p.unlink()
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return names


def test_single_map_runner_smoke():
    # Default policy set includes the non-island "unconstrained" policy, which must be dropped.
    names = _run("single_map_runner.py", "--output-name", "smoke_single_map",
                 "--spatial-trace-policies", "baseline_no_prioritisation")
    assert any(n.endswith("_road_islands.parquet") for n in names)


def test_multi_map_runner_smoke():
    # The dev sample's maps are 24 h apart.
    names = _run("interdependent_ci_societal_access.py", "--max-days", "2", "--major-timestep", "24",
                 "--output-name", "smoke_multi_map",
                 "--spatial-trace-policies", "population_impacts_islands_policy,population_impacts_unconstrained")
    islands = [n for n in names if n.endswith("_road_islands.parquet")]
    assert all("islands_policy" in n for n in islands)
    assert {"day0", "day1"} <= {n.rsplit("_", 3)[-3] for n in islands}, islands
    assert any("unconstrained" in n and not n.endswith("_road_islands.parquet") for n in names)
