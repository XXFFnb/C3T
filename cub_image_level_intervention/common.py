"""Fixed CUB evaluation identities and split-specific artifact paths."""
from pathlib import Path

from cub_concept_intervention.common import (
    BASE, BUDGETS, LOGIT_ATOL, LOGIT_RTOL, MAIN, METHODS as ARMS, NAMES as METHOD_NAMES,
    ORIGIN, P0, PAIRS, PROB_ATOL, ROOT, STAGEA_SHA, TOP3,
    ReadOnlyGuard, array_sha, csv_write as write_csv, identities, read as read_json,
    rows as read_rows, sha, write as write_json,
)

PACKAGE = Path(__file__).resolve().parent
DATA = ROOT / "data/CUB_200_2011"
P1 = ROOT / "cub_concept_intervention/runs/stagea0_ft0123"
SENSITIVITY = ROOT / "cub_val1196/runs/sensitivity_v1"
DEFAULT_OUTPUT = PACKAGE / "runs/val1196_cert4"
SUBSETS = ("all_selected", "proxy_agree", "proxy_disagree")
ALL_PAIRS = (*PAIRS, ("C", "B"), ("M", "D"))
P1_SEAL = "a7d141da457f614a1f6b69a5e130b27e7a8f44c1c8bf59a3abe190fa1bb7cb92"


def require(condition, message):
    if not condition:
        raise RuntimeError("CUB_IMAGE_INTERVENTION_STOP: " + message)
