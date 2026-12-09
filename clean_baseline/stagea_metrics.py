"""Count-based Stage A reporting; no optimization or dataset selection."""

import numpy as np


def ratio(a, b):
    return float(a / b) if b else None


class TaskCounts:
    def __init__(self):
        self.matrix = np.zeros((200, 200), dtype=np.int64)

    def update(self, logits, truth):
        prediction = logits.detach().argmax(1).cpu().numpy()
        y = truth.detach().cpu().numpy()
        self.matrix += np.bincount(200*y+prediction, minlength=40000).reshape(200, 200)

    def result(self):
        support = self.matrix.sum(1)
        predicted = self.matrix.sum(0)
        correct = self.matrix.diagonal()
        accuracy = np.divide(correct, support, out=np.zeros(200), where=support > 0)
        f1 = np.divide(2*correct, support+predicted, out=np.zeros(200), where=support+predicted > 0)
        return dict(overall_acc=ratio(correct.sum(), support.sum()),
                    macro_f1=float(f1.mean()), balanced_acc=float(accuracy[support > 0].mean()),
                    worst_class_acc=float(accuracy[support > 0].min()), images=int(support.sum())), [
            dict(class_id=i, support=int(support[i]), correct=int(correct[i]),
                 accuracy=float(accuracy[i]) if support[i] else None) for i in range(200)]


class ConceptCounts:
    def __init__(self):
        self.counts = np.zeros((4, 112), dtype=np.int64)  # TP,FN,FP,TN
        self.images = 0

    def update(self, probability, truth):
        p = probability.detach().cpu().numpy() > .5
        c = truth.detach().cpu().numpy() > .5
        assert p.shape == c.shape and p.shape[1] == 112
        self.counts += np.stack(((p & c).sum(0), (~p & c).sum(0),
                                 (p & ~c).sum(0), (~p & ~c).sum(0)))
        self.images += len(c)

    def result(self):
        tp, fn, fp, tn = self.counts.sum(1)
        return dict(accuracy=ratio(tp+tn, tp+fn+fp+tn), recall=ratio(tp, tp+fn),
                    fnr=ratio(fn, tp+fn), fpr=ratio(fp, fp+tn),
                    negative_recall=ratio(tn, tn+fp), images=self.images,
                    positive_support=int(tp+fn), negative_support=int(tn+fp)), [
            dict(concept_id=i, tp=int(a), fn=int(b), fp=int(c), tn=int(d),
                 recall=ratio(a, a+b), fnr=ratio(b, a+b), fpr=ratio(c, c+d))
            for i, (a, b, c, d) in enumerate(self.counts.T)]
