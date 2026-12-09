"""Opt-in constructor using the existing configuration without changing globals."""

from clean_baseline.sscbm import CleanSSCBM
from models.sscbm import SSCBM
from models.construction import construct_model


def construct_clean_model(*args, **kwargs):
    model = construct_model(*args, **kwargs)
    if type(model) is not SSCBM:
        raise ValueError("Clean baseline requires SemiSupervisedConceptEmbeddingModel")
    if model.intervention_policy is not None:
        raise ValueError("External intervention policies are outside the clean baseline")
    # Both classes have identical storage and module layout; only methods differ.
    model.__class__ = CleanSSCBM
    return model
