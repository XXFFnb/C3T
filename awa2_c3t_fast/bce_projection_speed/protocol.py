"""Separate execution provenance; existing experiment/source seals stay intact."""
from pathlib import Path
from ..common import ROOT, sha


def speed_source():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
