"""Exact pretrained tensor verification with only legacy BN-counter additions."""

import torch


def verify_pretrained_state(model, checkpoint_state, *, loaded_state=None):
    """Verify every original tensor; allow only registered, scalar int64-zero BN counters.

    loaded_state is an explicit test seam. Production callers use the actual
    model.state_dict(). No tensor is removed, normalized or skipped.
    """
    loaded = model.state_dict() if loaded_state is None else loaded_state
    missing = sorted(set(checkpoint_state) - set(loaded))
    if missing:
        raise ValueError(f"Missing original checkpoint keys: {missing}")
    for key, expected in checkpoint_state.items():
        actual = loaded[key]
        if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
            raise ValueError(f"Non-tensor state value: {key}")
        if actual.dtype != expected.dtype:
            raise ValueError(f"Dtype mismatch: {key}: {actual.dtype} != {expected.dtype}")
        if actual.shape != expected.shape:
            raise ValueError(f"Shape mismatch: {key}: {tuple(actual.shape)} != {tuple(expected.shape)}")
        if not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise ValueError(f"Tensor values differ: {key}")
    allowed = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
            key = f"{name}.num_batches_tracked" if name else "num_batches_tracked"
            allowed[key] = module.num_batches_tracked
    extras = sorted(set(loaded) - set(checkpoint_state))
    unknown = sorted(set(extras) - set(allowed))
    if unknown:
        raise ValueError(f"Unexpected loaded state keys: {unknown}")
    for key in extras:
        actual, registered = loaded[key], allowed[key]
        if (not isinstance(actual, torch.Tensor) or not isinstance(registered, torch.Tensor)
                or registered.dtype != torch.int64 or actual.dtype != registered.dtype):
            raise ValueError(f"Invalid BN counter integer dtype: {key}")
        if actual.shape != torch.Size([]) or registered.shape != torch.Size([]):
            raise ValueError(f"Invalid BN counter scalar shape: {key}")
        if actual.item() != 0:
            raise ValueError(f"Additional BN counter is not zero: {key}")
    return dict(status="PASS", original_tensor_count=len(checkpoint_state),
                exact_original_tensors_verified=len(checkpoint_state), loaded_tensor_count=len(loaded),
                additional_BN_counter_keys=extras, additional_BN_counter_count=len(extras),
                additional_counter_dtype="torch.int64", additional_counters_scalar_zero=True,
                ignored_original_tensors=0, missing_keys=[], unexpected_keys=[])
