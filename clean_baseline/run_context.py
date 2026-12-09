"""Explicit per-run audit storage; independent of the runner's import name."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import uuid

import numpy as np


def array_digest(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass
class IntegrationContext:
    output: Path
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: dict = field(default_factory=dict)
    trace: dict = field(default_factory=lambda: dict(
        test_access_attempts=[], historical_load_attempts=[], torch_loads=[], dataset_opens=Counter()))
    knn: dict = field(default_factory=dict)
    encoder: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    protected_paths: set = field(default_factory=set)
    events: dict = field(default_factory=lambda: dict(
        optimizer_step_calls=0, formal_training_calls=0, backward_calls=0,
        autograd_grad_calls=0, clean_run_step_calls=0, forward_calls=0,
        test_access_attempts=[], historical_checkpoint_access_attempts=[],
        old_report_write_attempts=[], dataset_open_events={}, call_records=[],
        loss_records=[], spatial_shape_records=[]))

    def record_fit(self, features):
        if "reference_features" in self.knn:
            raise ValueError("KNN reference was already recorded for this run")
        self.knn["reference_features"] = np.array(features, copy=True)
        self.sources["reference_features_sha256"] = array_digest(features)
        self.sources["loader_context_run_id"] = self.run_id

    def record_query(self, features, distances, local_indices):
        if "local_indices" in self.knn:
            raise ValueError("KNN query was already recorded for this run")
        for name, value in (("features", features), ("distances", distances), ("local_indices", local_indices)):
            self.knn[name] = np.array(value, copy=True)
            self.sources[name+"_sha256"] = array_digest(value)

    def validate_neighbors(self, reference, mapped, permission, *, k):
        required = {"reference_features", "features", "distances", "local_indices"}
        missing = sorted(required - self.knn.keys())
        if missing:
            raise ValueError(f"Missing KNN audit evidence: {missing}")
        reference, mapped, permission = map(np.asarray, (reference, mapped, permission))
        features, local, distances = (self.knn[name] for name in ("features", "local_indices", "distances"))
        if permission.dtype != np.bool_ or permission.ndim != 1:
            raise ValueError("Expected one boolean permission per query")
        if features.ndim != 2 or len(features) != len(permission) or not np.isfinite(features).all():
            raise ValueError("Invalid query features or query length")
        if reference.ndim != 1 or not np.issubdtype(reference.dtype, np.integer):
            raise ValueError("Expected integer global reference indices")
        if not len(reference) or not np.array_equal(reference, np.flatnonzero(permission)):
            raise ValueError("Reference must equal the ordered, legal L membership")
        if local.shape != (len(permission), k) or distances.shape != local.shape or mapped.shape != local.shape:
            raise ValueError("Incorrect KNN query count or neighbor length")
        if not np.issubdtype(local.dtype, np.integer) or not np.issubdtype(mapped.dtype, np.integer):
            raise ValueError("Neighbor indices must be integers")
        if (local < 0).any() or (local >= len(reference)).any():
            raise ValueError("Local neighbor index is outside legal L reference")
        if not np.isfinite(distances).all() or (distances < 0).any():
            raise ValueError("Invalid KNN distances")
        if not np.array_equal(mapped, reference[local]):
            raise ValueError("Local/global KNN mapping differs")
        if not np.array_equal(self.knn["reference_features"], features[reference]):
            raise ValueError("Reference feature order differs from global L order")
        for name in required:
            if array_digest(self.knn[name]) != self.sources[name+"_sha256"]:
                raise ValueError(f"KNN evidence was modified: {name}")
        self.knn["reference_global_indices"] = reference.copy()
        self.knn["global_indices"] = mapped.copy()
        self.sources.update(reference_global_indices_sha256=array_digest(reference),
                            global_indices_sha256=array_digest(mapped), integration_context_run_id=self.run_id)
        return dict(run_id=self.run_id, exact_local_global_mapping=True, references_only_L=True,
                    reference_count=len(reference), query_count=len(permission), k=k,
                    loader_and_integration_share_context=True)
