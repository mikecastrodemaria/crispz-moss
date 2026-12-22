"""Shared pytest plumbing for the CPU suite.

The engine keeps its session state in module globals of cz_pipeline (BASE_REPO,
ZIMAGE_TRANSFORMER, GUIDANCE, PRECISION, ...). Tests set them freely, and three of them
forgot to put them back (test_model_swap leaves BASE_REPO on FLUX.2-klein-4B,
test_improve_wiring and test_variants_wiring leave GUIDANCE at 0, test_model_swap also
leaves a _load_transformer stub that throws), which only showed up
when the whole suite ran in ONE process (`pytest tests -q`: two failures in
test_moss_wiring, 22/12/2026). The CI gate, tools/run_tests.py, runs each file in its own
interpreter and never saw it. The fixture below snapshots those globals before each test
and restores them after, so the two ways of running the suite agree.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ENGINE_GLOBALS = ("BASE_REPO", "ZIMAGE_TRANSFORMER", "OMNI_MODEL", "GUIDANCE", "PRECISION",
                   "OFFLOAD_MODE", "LORAS", "_BASE_PIPE", "_LOADED_KEY", "_load_transformer")


@pytest.fixture(autouse=True)
def _restore_engine_globals():
    P = sys.modules.get("cz_pipeline")
    before = {k: getattr(P, k) for k in _ENGINE_GLOBALS if P is not None and hasattr(P, k)}
    yield
    P = sys.modules.get("cz_pipeline")
    if P is None:
        return
    for k, v in before.items():
        if getattr(P, k, v) is not v and getattr(P, k, None) != v:
            setattr(P, k, v)
