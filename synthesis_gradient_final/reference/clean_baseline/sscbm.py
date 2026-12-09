"""Permission and pseudo-target corrections, using the existing SSCBM modules."""

import torch

from models.sscbm import SSCBM
from cem.metrics.accs import compute_accuracy
from train.utils import compute_accuracy as task_accuracy


PSEUDO_BOUNDARY_ATOL = 1e-6
NEIGHBOR_WEIGHT_SUM_ATOL = 1e-6


def repair_pseudo_boundary(raw, *, diagnostics=None):
    """Correct only verified rounding drift; reject genuinely invalid targets."""
    if raw.numel() == 0 or not torch.isfinite(raw).all():
        raise ValueError("Pseudo concepts must be nonempty and finite")
    excess = torch.maximum((-raw).clamp_min(0), (raw-1).clamp_min(0))
    if (excess > PSEUDO_BOUNDARY_ATOL).any():
        raise ValueError("Pseudo concept boundary error exceeds fixed absolute tolerance 1e-6")
    corrected = raw.clamp(0,1)
    if not torch.isfinite(corrected).all() or (corrected < 0).any() or (corrected > 1).any():
        raise ValueError("Repaired pseudo concepts are outside [0,1]")
    interior = (raw >= 0) & (raw <= 1)
    if not torch.equal(corrected[interior],raw[interior]):
        raise ValueError("Legal pseudo concept values changed")
    if diagnostics is not None:
        diagnostics.update(raw_min=float(raw.detach().min()),raw_max=float(raw.detach().max()),
            corrected_min=float(corrected.detach().min()),corrected_max=float(corrected.detach().max()),
            below_zero=int((raw<0).sum()),above_one=int((raw>1).sum()),
            corrected_elements=int((raw != corrected).sum()),
            max_correction=float((corrected-raw).detach().abs().max()),
            legal_values_unchanged=True,boundary_atol=PSEUDO_BOUNDARY_ATOL)
    return corrected


def normalized_pseudo_concepts(nbr_c, nbr_w, *, diagnostics=None):
    """The original normalized weighted sum, with strict numerical validation."""
    if nbr_c.ndim != 3 or nbr_w.shape != nbr_c.shape[:2] or nbr_w.shape[1] == 0:
        raise ValueError("Expected concepts [B,K,C] and weights [B,K], K > 0")
    if not torch.isfinite(nbr_w).all() or (nbr_w < 0).any():
        raise ValueError("Neighbor weights must be finite and nonnegative")
    if not torch.isfinite(nbr_c).all() or (nbr_c < 0).any() or (nbr_c > 1).any():
        raise ValueError("Neighbor concepts must be finite and strictly inside [0,1]")
    if not torch.allclose(nbr_w.sum(1), torch.ones_like(nbr_w[:, 0]),
                          atol=NEIGHBOR_WEIGHT_SUM_ATOL,rtol=0):
        raise ValueError("Neighbor weights must already sum to one")
    raw = (nbr_c * nbr_w.unsqueeze(-1)).sum(dim=1).float()
    return repair_pseudo_boundary(raw,diagnostics=diagnostics)


class CleanSSCBM(SSCBM):
    """Same parameter layout, optimizer, task path and spatial alignment path.

    Ordinary inference never accepts GT interventions. Training interventions
    retain the original shared concept mask, restricted to authorized rows.
    """

    def _forward(self, x, c=None, y=None, l=None, train=False,
                 intervention_idxs=None, **kwargs):
        if self.intervention_policy is not None or intervention_idxs is not None:
            raise ValueError("Clean baseline does not enable external GT intervention policies")
        if train:
            if c is None or l is None or l.dtype != torch.bool or l.shape != (x.shape[0],):
                raise ValueError("Training requires concept values and an explicit boolean permission mask")
            # Read only authorized concept rows. NaN/sentinel values in U never
            # enter the forward graph, even through zero times GT multiplication.
            permitted_c = torch.zeros_like(c)
            permitted_c[l] = c[l]
            if self.training_intervention_prob != 0:
                mask = torch.bernoulli(self.ones * self.training_intervention_prob)
                intervention_idxs = mask.to(c.device).expand(c.shape[0], -1) * l[:, None]
            c = permitted_c
        else:
            c, y, l = None, None, None
        return super()._forward(x, c=c, y=y, l=l, train=train,
                                intervention_idxs=intervention_idxs, **kwargs)

    def _run_step(self, batch, batch_idx, train=False, intervention_idxs=None):
        x, y, c, l, nbr_c, nbr_w, competencies, prev_interventions = self._unpack_batch(batch)
        if l is None or l.dtype != torch.bool or l.shape != (x.shape[0],):
            raise ValueError("A boolean concept permission mask is required")
        outputs = self._forward(x, c=c, y=y, l=l, train=train,
                                competencies=competencies,
                                prev_interventions=prev_interventions,
                                intervention_idxs=intervention_idxs)
        c_sem, _, spatial_q, y_pred = outputs[:4]
        task_loss = self.loss_task(y_pred, y)
        # Empty subset BCE means NaN in the original implementation. A graph-
        # connected zero keeps all-unlabeled and all-labeled batches valid.
        labeled_loss = (self.loss_concept_labeled(c_sem[l], c[l])
                        if l.any() else c_sem.sum() * 0)
        unlabeled_loss = spatial_q.sum() * 0
        self.last_pseudo_numeric = dict(status="EMPTY_U",corrected_elements=0,max_correction=0.)
        if (~l).any():
            self.last_pseudo_numeric = dict(status="PASS")
            pseudo = normalized_pseudo_concepts(nbr_c, nbr_w,diagnostics=self.last_pseudo_numeric)
            if not torch.isfinite(pseudo[~l]).all() or (pseudo[~l]<0).any() or (pseudo[~l]>1).any():
                raise ValueError("Spatial BCE target must be finite and strictly inside [0,1]")
            self.last_pseudo_numeric.update(diagnostics_scope="all batch neighbor targets; BCE consumes U only",
                BCE_U_rows=int((~l).sum()),BCE_target_min=float(pseudo[~l].detach().min()),
                BCE_target_max=float(pseudo[~l].detach().max()))
            unlabeled_loss = self.loss_concept_unlabeled(spatial_q[~l].float(), pseudo[~l])
        loss = (task_loss + self.concept_loss_weight_labeled * labeled_loss
                + self.concept_loss_weight_unlabeled * unlabeled_loss)
        if l.any():
            (c_acc, c_auc, c_f1), _ = compute_accuracy(c_sem[l], y_pred[l], c[l], y[l])
        else:
            c_acc = c_auc = c_f1 = float("nan")  # No authorized metric support.
        y_acc, y_auc, y_f1 = task_accuracy(y_pred, y)
        result = dict(c_acc=c_acc, c_auc=c_auc, c_f1=c_f1,
                      y_acc=y_acc, y_auc=y_auc, y_f1=y_f1,
                      c_loss_labeled=labeled_loss.detach(),
                      c_loss_unlabeled=unlabeled_loss.detach(),
                      task_loss=task_loss.detach(), loss=loss.detach(),
                      avg_c_y_acc=(c_acc + y_acc) / 2,
                      c_labeled_count=int(l.sum()))
        return loss, result
