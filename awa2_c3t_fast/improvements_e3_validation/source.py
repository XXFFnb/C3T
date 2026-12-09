"""Training-only provenance for the frozen three-seed E3 confirmation."""
from pathlib import Path

from ..common import PACKAGE, sha


def training_source():
    paths = [
        Path(__file__).with_name('train.py'),
        Path(__file__).with_name('preflight.py'),
        PACKAGE/'improvements_e3/train.py',
        PACKAGE/'improvements/train.py',
    ]
    return {str(path.relative_to(PACKAGE.parent)): sha(path)
            for path in sorted(paths)}
