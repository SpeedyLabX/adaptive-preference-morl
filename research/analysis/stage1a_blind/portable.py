"""Load the frozen blind analysis from any clone location, without editing it.

``blind_analysis.py`` is frozen (see ``FREEZE_CANDIDATE.sha256``) and was written with the
authors' absolute checkout path in its ``REPO`` constant. This loader verifies the frozen
file's SHA-256, replaces that one constant in memory with this clone's root, and executes the
unchanged source with ``__file__`` still pointing at the frozen file, so the recorded
``analysis_code`` hash is unaffected. The file on disk is never modified.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "blind_analysis.py"
REPO_ROOT = HERE.parents[2]
ORIGINAL_LINE = 'REPO = Path("/home/heiisme/projects/Research/adaptive-preference-morl")'


def _frozen_sha256() -> str:
    for line in (HERE / "FREEZE_CANDIDATE.sha256").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == FROZEN.name:
            return parts[0]
    raise RuntimeError("blind_analysis.py is not listed in FREEZE_CANDIDATE.sha256")


def load() -> types.ModuleType:
    """Return the frozen ``blind_analysis`` module, rooted at this clone."""
    if "blind_analysis" in sys.modules:
        return sys.modules["blind_analysis"]
    raw = FROZEN.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != _frozen_sha256():
        raise RuntimeError(f"blind_analysis.py does not match its frozen SHA-256 (got {actual})")
    source = raw.decode("utf-8")
    if source.count(ORIGINAL_LINE) != 1:
        raise RuntimeError("expected exactly one REPO constant in blind_analysis.py")
    source = source.replace(ORIGINAL_LINE, f"REPO = Path({str(REPO_ROOT)!r})")
    module = types.ModuleType("blind_analysis")
    module.__file__ = str(FROZEN)
    sys.modules["blind_analysis"] = module
    try:
        exec(compile(source, str(FROZEN), "exec"), module.__dict__)
    except BaseException:
        del sys.modules["blind_analysis"]
        raise
    return module
