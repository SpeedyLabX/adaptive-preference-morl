#!/usr/bin/env python3
"""Run the frozen Stage 1A blind analysis from any clone location.

Takes the same arguments as ``blind_analysis.py``; see ``portable.py`` for how the frozen file
is verified and loaded unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from portable import load

if __name__ == "__main__":
    load().main()
