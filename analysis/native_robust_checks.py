"""User-run checks for the fixed pilot. Importing does not run checks."""
import itertools
import pickle
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.native_robust_data import (ROOT, json_read, json_new, sha, read_cache,
    verify_manifest, load_frozen_source, verify_state, sanitize_rows, build_train_support)
from models.dcgfs_native_robust import (require, freeze_except_head, probability_intervals,
    native_robust_loss, fixed_objective)


def run_checks(c, device, guard):
    out, manifest = verify_manifest(c, guard)
    require(not (out / "runtime_checks.json").exists(), "Checks already completed; no overwrite")
    observations = {}

    # Full competitor-specific support and the distinction between a CE upper
    # bound and a single jointly attainable worst case, on a tiny exhaustive box.
    head = nn.Linear(4, 3).double()
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1., -.2, .4, -.7], [-.3, .8, -.9, .1],
                                        [.2, -.5, .6, .9]], dtype=torch.float64))
        head.bias.copy_(torch.tensor([.1, -.2, .3], dtype=torch.float64))
    z = torch.tensor([[[.2, -.4], [.7, .1]]], dtype=torch.float64)
    d = torch.tensor([[[1., .3], [-.4, .8]]], dtype=torch.float64)
    p = torch.tensor([[.3, .9]], dtype=torch.float64)
    radii = torch.tensor([[.1, .2]], dtype=torch.float64)
    y = torch.tensor([1])
    logits, ce, bound, h = native_robust_loss(head, z, p, d, y, radii, chunk=1)
    ell, upper = probability_intervals(p, radii)
    corner_logits, corner_ce = [], []
    for bits in itertools.product((0, 1), repeat=2):
        delta = torch.stack([upper[0, j] if bit else ell[0, j] for j, bit in enumerate(bits)])[None]
        f = head((z + d * delta[..., None]).flatten(1))
        corner_logits.append((f - f[:, y.item()]).detach())
        corner_ce.append(F.cross_entropy(f, y))
    exact_h = (torch.cat(corner_logits).max(0).values - (logits - logits[:, 1])[0]).detach()
    torch.testing.assert_close(h[0], exact_h, atol=1e-12, rtol=1e-12)
    require(float(h[0, 1]) == 0., "True-class support is not zero")
    maximum = torch.stack(corner_ce).max()
    require(bound.item() + 1e-12 >= maximum.item() >= ce.item() - 1e-12, "Corner bound failed")
    observations["corner_bound"] = dict(native_ce=float(ce.detach()), exact_max=float(maximum.detach()),
                                       analytic_upper=float(bound.detach()), correct_class_h=0.)
    zero = torch.zeros_like(radii)
    _, ce0, bound0, _ = native_robust_loss(head, z, p, d, y, zero)
    gc = torch.autograd.grad(ce0.mean(), tuple(head.parameters()), retain_graph=True)
    gb = torch.autograd.grad(bound0.mean(), tuple(head.parameters()))
    torch.testing.assert_close(ce0, bound0, atol=1e-12, rtol=1e-12)
    for left, right in zip(gc, gb):
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)
    observations["zero_radius_values_and_gradients"] = "PASS"
    edge_p = torch.tensor([[0., 1., .01, .99, .5]], dtype=torch.float64)
    edge_r = torch.tensor([[.1, .1, .2, .2, 0.]], dtype=torch.float64)
    lo, hi = probability_intervals(edge_p, edge_r)
    require(((edge_p + lo >= -1e-15) & (edge_p + hi <= 1 + 1e-15)).all(),
            "Boundary probability legality failed")
    torch.testing.assert_close(hi - lo, 2 * edge_r, atol=1e-15, rtol=0)
    require((lo <= 0).all() and (hi >= 0).all() and lo[0, -1] == hi[0, -1] == 0,
            "Boundary anchor/zero-radius failed")
    observations["boundary_and_empty_support"] = "PASS"

    train, val = read_cache(out / "train_native.npz"), read_cache(out / "val_native.npz")
    support, identities = read_cache(out / "support.npz"), json_read(out / "identities.json")
    if manifest.get("inherited_content_overlap") is not None:
        from analysis.native_robust_data import verify_known_content_overlap
        observed_overlap = verify_known_content_overlap(identities["train"], identities["val"])
        require(observed_overlap == manifest["inherited_content_overlap"], "Inherited duplicate policy changed")
        observations["inherited_content_overlap"] = observed_overlap
        observations["validation_content_independent"] = False
    from analysis.native_robust_evaluation import task_metrics
    c0 = task_metrics(val["labels"], val["logits"], c["report_pairs"])[0]
    require((c0["correct"], c0["target_support"], c0["target_correct"],
             c0["base_support"], c0["base_correct"], c0["target_to_base_count"])
            == (867, 30, 19, 22, 13, 0), "C0 reporting definitions/counts did not replay")
    observations["C0_full200_reporting_counts"] = c0
    allowed_keys = {"p", "z", "d", "logits", "labels", "image_ids", "physical_keys",
                    "global_indices", "concept_L"}
    require(set(train) == set(val) == allowed_keys, "Unexpected cached GT/data field")
    require(train["z"].shape == train["d"].shape == (4796, 112, 32)
            and val["z"].shape == val["d"].shape == (1198, 112, 32), "Cache geometry mismatch")
    require(int(train["concept_L"].sum()) == 600 and not val["concept_L"].any(), "Concept permission mismatch")
    require(not set(train["image_ids"]).intersection(val["image_ids"])
            and not set(train["physical_keys"]).intersection(val["physical_keys"]), "Split overlap")
    require(np.array_equal(np.flatnonzero(train["concept_L"]),
                           identities["authorized_L_global_indices"]), "Actual L membership differs")
    # Remove unauthorized GT fields entirely, rather than merely setting them to zero.
    with (ROOT / c["train"]).open("rb") as f:
        raw = pickle.load(f)
    for i, row in enumerate(raw):
        if not train["concept_L"][i]:
            del row["attribute_label"]
    clean, permitted = sanitize_rows(raw, "train", identities["authorized_L_global_indices"])
    rebuilt = build_train_support(train["p"], train["labels"], train["logits"], permitted)
    for name in rebuilt:
        np.testing.assert_array_equal(rebuilt[name], support[name])
    require([r["image_id"] for r in clean] == list(train["image_ids"]), "Actual TRAIN IDs differ")
    del raw, permitted, rebuilt, clean
    with (ROOT / c["val"]).open("rb") as f:
        raw = pickle.load(f)
    for row in raw:
        del row["attribute_label"]
    clean, concepts = sanitize_rows(raw, "val")
    require(not concepts and [r["image_id"] for r in clean] == list(val["image_ids"]),
            "VAL GT permission/identity failed")
    del raw, clean
    observations["actual_U_and_VAL_GT_fields_deleted"] = "Train D/prototypes/rival/scales invariant"
    for arm in ("hn", "hr"):
        lo, hi = probability_intervals(torch.from_numpy(train["p"]),
                                       torch.from_numpy(support["radii_" + arm]))
        np.testing.assert_array_equal(lo.numpy(), support["ell_" + arm])
        np.testing.assert_array_equal(hi.numpy(), support["upper_" + arm])
    hn_width = support["upper_hn"] - support["ell_hn"]
    hr_width = support["upper_hr"] - support["ell_hr"]
    np.testing.assert_allclose(np.sort(hn_width, 1), np.sort(hr_width, 1), atol=2e-7, rtol=0)
    np.testing.assert_array_equal((hn_width > 0).sum(1), (hr_width > 0).sum(1))
    np.testing.assert_array_equal(support["mask_hn"].sum(1), support["mask_hr"].sum(1))
    require(support["schedule"].shape == (20, 74, 64), "Schedule shape mismatch")
    generator = torch.Generator().manual_seed(0)
    for epoch in range(20):
        expected = torch.randperm(4796, generator=generator)[:4736].numpy().reshape(74, 64)
        np.testing.assert_array_equal(support["schedule"][epoch], expected)
    observations["actual_random_D_width_and_schedule_matching"] = "PASS"

    model, state = load_frozen_source(c, device)
    actual_head = freeze_except_head(model)
    xb = {k: torch.from_numpy(train[k][:64]).to(device) for k in ("z", "p", "d", "labels", "logits")}
    torch.testing.assert_close(actual_head(xb["z"].flatten(1)), xb["logits"], atol=3e-4, rtol=1e-5)
    radii = torch.from_numpy(support["radii_hn"][:64]).to(device)
    logits, ce, bound, h = native_robust_loss(actual_head, xb["z"], xb["p"], xb["d"],
                                            xb["labels"], radii)
    require(h.shape == (64, 200)
            and torch.count_nonzero(h.gather(1, xb["labels"][:, None])) == 0, "Full200/true h failed")
    bases = torch.tensor(sorted({b for _, b in c["report_pairs"]}), device=device)
    loss, _ = fixed_objective(logits, ce, bound, xb["logits"], xb["labels"], bases, "hn")
    loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith("c2y_model."):
            require(parameter.grad is not None and torch.isfinite(parameter.grad).all(),
                    "Head gradient absent/nonfinite")
        else:
            require(not parameter.requires_grad and parameter.grad is None, "Nonhead gradient: " + name)
    observations["actual_gradient_norms"] = {
        n: float(p.grad.detach().norm()) for n, p in model.named_parameters()
        if n.startswith("c2y_model.")}
    observations["frozen_parameters_with_grad"] = sum(
        p.grad is not None for n, p in model.named_parameters() if not n.startswith("c2y_model."))
    optimizer = torch.optim.Adam(actual_head.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8)
    optimizer.step()  # Disposable probe, NOT a formal training arm or a C0 file write.
    verify_state(model, state, exclude_head=True)
    require(any(not torch.equal(model.state_dict()[k].cpu(), state[k])
                for k in ("c2y_model.0.weight", "c2y_model.0.bias")), "Probe did not update head")
    model.zero_grad(set_to_none=True)
    model.load_state_dict(state, strict=True)
    verify_state(model, state)
    observations["strict_C0_cache_replay_and_disposable_head_only_probe"] = "PASS"
    observations["nonhead_parameters_and_all_BN_buffers_unchanged"] = "PASS"
    guard.clean()
    json_new(out / "runtime_checks.json", dict(status="PASS", observations=observations,
        manifest_sha256=sha(out / "manifest.json"), formal_optimizer_steps=0,
        disposable_probe_steps=1, test_accessed=False, access_events=dict(guard.events)))
    print("CHECKS_COMPLETE: formal training steps=0; disposable probe=1", flush=True)


if __name__ == "__main__":
    raise SystemExit("Use: .venv/bin/python native_rival_robust.py check --device cuda")
