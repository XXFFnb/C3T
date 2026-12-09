"""Fresh-process import checks; do not preload models.sscbm in the child."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clean_baseline/runs/stagea_seed0_numeric_repair/checks"


class FreshImportChecks(unittest.TestCase):
    def fresh(self, name, source):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run([sys.executable, "-c", source], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=60)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"import_regression_{name}.json").write_text(json.dumps(dict(
            executable=sys.executable, source=source, returncode=result.returncode,
            stdout=result.stdout, stderr=result.stderr, PYTHONPATH_removed=True), indent=2)+"\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IMPORT_PASS", result.stdout)

    def test_constructor_first(self):
        self.fresh("constructor_first", "import sys; assert 'models.sscbm' not in sys.modules; "
                   "from clean_baseline.construction import construct_clean_model; "
                   "import cem.metrics.accs as accs; print(accs.__file__); print('IMPORT_PASS')")

    def test_stagea_first(self):
        self.fresh("stagea_first", "import sys; assert 'models.sscbm' not in sys.modules; "
                   "from clean_baseline import stagea_seed0; "
                   "assert not hasattr(stagea_seed0, 'train'); print('IMPORT_PASS')")

    def test_loader_then_constructor(self):
        self.fresh("loader_then_constructor", "import sys; "
                   "from clean_baseline.cub import load_clean_train_validation; "
                   "assert 'models.sscbm' not in sys.modules; "
                   "from clean_baseline.construction import construct_clean_model; print('IMPORT_PASS')")
