"""CPU-only permission and gradient-route checks for P0 objectives."""


def main():
    import numpy as np
    import torch

    from .objectives import authorized_neighbor_pseudolabels, masked_bce, topk_c3t

    targets = np.array([[1.0, np.nan, np.nan], [0.0, 1.0, np.nan],
                        [np.nan, np.nan, np.nan]], dtype=np.float32)
    valid = np.isfinite(targets)
    legal = np.array([True, True, False])
    neighbors = np.array([[0, 1], [0, 1], [1, 0]], dtype=np.int64)
    weights = np.full((3, 2), 0.5, dtype=np.float64)
    pseudo, pseudo_valid = authorized_neighbor_pseudolabels(targets, valid, legal, neighbors, weights)
    if not np.isnan(pseudo[2, 2]) or not pseudo_valid[2, 0] or not pseudo_valid[2, 1]:
        raise AssertionError("authorized neighbor aggregation lost valid support")
    if pseudo[2, 0] != 0.5 or pseudo[2, 1] != 1.0:
        raise AssertionError("authorized neighbor aggregation changed fixed weighted means")
    if pseudo_valid[legal].any() or not np.isnan(pseudo[legal]).all():
        raise AssertionError("U pseudo-label output must not duplicate raw TRAIN-L labels")
    pseudo_tensor = torch.from_numpy(pseudo)
    pseudo_mask = torch.from_numpy(pseudo_valid & ~legal[:, None])
    pseudo_probabilities = torch.full_like(pseudo_tensor, 0.5, requires_grad=True)
    pseudo_loss = masked_bce(pseudo_probabilities, pseudo_tensor, pseudo_mask)
    if not torch.isfinite(pseudo_loss):
        raise AssertionError("U-only pseudo BCE was contaminated by masked TRAIN-L/invalid cells")

    probs = torch.tensor([[0.8, 0.4], [0.3, 0.7]], requires_grad=True)
    raw = torch.tensor([[1.0, float("nan")], [float("nan"), float("nan")]])
    mask = torch.isfinite(raw)
    loss = masked_bce(probs, raw, mask, torch.tensor([True, False]))
    if not torch.isfinite(loss):
        raise AssertionError("NaN in an invalid raw label contaminated masked BCE")
    gradient, = torch.autograd.grad(loss, probs)
    if not gradient[0, 0] or gradient[0, 1] != 0 or gradient[1].abs().sum() != 0:
        raise AssertionError("masked BCE gradient escaped valid authorized labels")

    positive = torch.tensor([[[1.0], [0.7]]], requires_grad=True)
    negative = torch.tensor([[[0.1], [0.2]]], requires_grad=True)
    head_weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
                               requires_grad=True)
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]], requires_grad=True)
    labels = torch.tensor([0])
    raw_targets = torch.tensor([[1.0, 0.0]])
    raw_valid = torch.tensor([[True, True]])
    permission = torch.tensor([True])
    states = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    reliable = torch.ones_like(states, dtype=torch.bool)
    c3t, bundle = topk_c3t(logits, positive, negative, labels, raw_targets, raw_valid,
                           permission, states, reliable, head_weight, 3)
    grad_positive, grad_negative, grad_logits, grad_head = torch.autograd.grad(
        c3t, (positive, negative, logits, head_weight), allow_unused=True)
    if bundle["valid_triples"] != 6 or grad_positive is None or grad_negative is None:
        raise AssertionError("P0 Top-3 did not expose all authorized eligible triples")
    if not torch.all((bundle["sign"][bundle["mask"]] == 1)
                     | (bundle["sign"][bundle["mask"]] == -1)):
        raise AssertionError("valid P0 triplets must use binary class-state differences")
    if grad_logits is not None or grad_head is not None:
        raise AssertionError("P0 C3T gradient escaped Context-only direct route")
    if not torch.isfinite(grad_positive).all() or not torch.isfinite(grad_negative).all():
        raise AssertionError("P0 Context gradient is nonfinite")

    invalid_states = states.clone()
    invalid_states[1, 0] = 0.5
    try:
        topk_c3t(logits.detach(), positive.detach(), negative.detach(), labels,
                 raw_targets, raw_valid, permission, invalid_states, reliable,
                 head_weight.detach(), 3)
    except ValueError as error:
        if "binary polarity sign" not in str(error):
            raise
    else:
        raise AssertionError("P0 accepted a valid triplet with a non-binary polarity sign")
    print("P0_SYNTHETIC_OBJECTIVES_PASS", "masked_BCE", True,
          "L_only_pseudolabel_source", True, "Top3_context_only", True)


if __name__ == "__main__":
    main()
