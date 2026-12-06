"""Make the frozen tests import the clone-portable copy of the frozen blind analysis."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from portable import load

load()
