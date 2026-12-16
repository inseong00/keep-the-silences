#!/usr/bin/env python3
"""Compatibility shim between this project and the installed av-benchmark.

Development used an av-benchmark variant exposing `av_bench.extract_v2` and an
`evaluate(pe_av_cache=...)` keyword. The public `hkchengrex/av-benchmark@f351b9a`
ships `av_bench.extract.extract()` and an `evaluate()` without `pe_av_cache`;
the public `extract()` writes every cache file `evaluate()` needs for the metrics
reported in the paper (FD-VGGish/PANNs, KL-PaSST, CLAP).

`get_extract_v2()` returns `extract_v2` if present, otherwise a wrapper around the
public `extract()`; `evaluate_compat()` drops keywords the installed `evaluate()`
does not accept. Set $AVBENCH_ROOT if av-benchmark is not a sibling of Foley-Omni.
"""

import inspect
import os
import sys
from pathlib import Path

DEFAULT_AVBENCH_ROOT = Path(__file__).resolve().parents[2] / "av-benchmark"


def avbench_root() -> Path:
    """av-benchmark checkout to put on sys.path. Override with $AVBENCH_ROOT."""
    return Path(os.environ.get("AVBENCH_ROOT", DEFAULT_AVBENCH_ROOT)).expanduser()


def ensure_on_path(root: Path = None) -> Path:
    root = Path(root) if root is not None else avbench_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def get_extract_v2():
    """Return an `extract_v2`-compatible callable (fork's if present, else a shim)."""
    try:
        from av_bench.extract_v2 import extract_v2  # noqa: F401  (private fork)
        return extract_v2
    except ImportError:
        pass

    from av_bench.extract import extract

    def extract_v2_shim(*, gt_audio_path, output_path, ref_audio_path=None, **kwargs):
        # ref_audio_path is ACMAudio-only (reference-set FD); this project never sets it.
        if ref_audio_path is not None:
            raise NotImplementedError(
                "ref_audio_path needs the private av-benchmark fork; "
                "the public av_bench.extract() has no reference-set mode")
        return extract(Path(gt_audio_path), Path(output_path), **kwargs)

    return extract_v2_shim


def evaluate_compat(**kwargs):
    """Call av_bench.evaluate.evaluate(), dropping kwargs this version lacks."""
    from av_bench.evaluate import evaluate

    accepted = inspect.signature(evaluate).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        return evaluate(**kwargs)

    dropped = [k for k in kwargs if k not in accepted]
    for k in dropped:
        kwargs.pop(k)
    if dropped:
        import logging
        logging.getLogger(__name__).info(
            "av_bench.evaluate() does not accept %s -- dropped (public av-benchmark)",
            ", ".join(sorted(dropped)))
    return evaluate(**kwargs)
