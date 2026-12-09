"""CPU-only algebra and gradient-route check for P1 objective primitives."""

from types import SimpleNamespace


def main():
    import torch
    from torch.nn import functional as F
    from .objectives import margin_losses

    torch.manual_seed(711031)
    batch, concepts, width, classes = 4, 7, 5, 9
    positive = torch.randn(batch, concepts, width, requires_grad=True)
    negative = torch.randn(batch, concepts, width, requires_grad=True)
    probability = torch.sigmoid(torch.randn(batch, concepts, requires_grad=True))
    probability.retain_grad()
    head = torch.nn.Linear(concepts * width, classes)
    embedding = probability[:, :, None] * positive + (1 - probability[:, :, None]) * negative
    logits = F.linear(embedding.flatten(1), head.weight, head.bias)
    labels = torch.tensor([0, 2, 4, 6])
    rivals = torch.tensor([[1, 3, 8], [0, 4, 7], [1, 3, 5], [0, 2, 8]])
    mask = torch.zeros(batch, concepts, 3, dtype=torch.bool)
    mask[:, :4] = True
    bundle = {"mask": mask, "rivals": rivals}
    model = SimpleNamespace(core=SimpleNamespace(c2y_model=[head]))
    outputs = {"logits": logits, "positive": positive, "negative": negative, "p": probability}
    losses = margin_losses(model, outputs, labels, bundle)
    torch.testing.assert_close(losses["Margin-Native"], losses["Margin-Detached"], atol=0, rtol=0)
    if losses["valid_triples"] != int(mask.sum()):
        raise AssertionError("masked triple count changed")
    native_gradients = torch.autograd.grad(losses["Margin-Native"],
        (positive, negative, probability, head.weight), retain_graph=True, allow_unused=True)
    detached_gradients = torch.autograd.grad(losses["Margin-Detached"],
        (positive, negative, probability, head.weight), allow_unused=True)
    if any(value is None or not torch.isfinite(value).all() or not bool(value.abs().sum())
           for value in native_gradients):
        raise AssertionError("Margin-Native did not use all expected task paths")
    if any(detached_gradients[index] is None or not bool(detached_gradients[index].abs().sum())
           for index in (0, 1)):
        raise AssertionError("Margin-Detached missed valid target Context")
    if detached_gradients[2] is not None or detached_gradients[3] is not None:
        raise AssertionError("Margin-Detached gradient escaped to p or classifier head")
    if losses["detached_margin"].shape != mask.shape:
        raise AssertionError("Margin-Detached layout differs from C3T mask")
    print("P1_SYNTHETIC_OBJECTIVES_PASS", "valid_triples", int(mask.sum()),
          "Margin-Native_and_Detached_forward_equal", True,
          "Detached_p_head_gradients_absent", True)


if __name__ == "__main__":
    main()
