"""Fixed Stage B sampling; no model, concept lookup or validation feedback."""

import numpy as np
import torch


def build_schedule(labels, pairs, arm, seed=0):
    labels=np.asarray(labels)
    if arm not in ('C1','C2') or len(labels)!=4796:
        raise ValueError('Stage B requires C1/C2 and the unchanged 4796 training rows')
    selected=sorted({int(p[key]) for p in pairs for key in ('target','base')})
    if len(pairs)!=5 or len(selected)!=10:
        raise ValueError('The frozen seed0 protocol requires five distinct target/base pairs')
    uniform_generator=torch.Generator().manual_seed(seed)
    replay_generator=np.random.default_rng(seed)
    pools={c:np.flatnonzero(labels==c) for c in selected}
    if any(len(p)==0 for p in pools.values()):
        raise ValueError('Empty replay class pool')
    decks={c:replay_generator.permutation(pools[c]).tolist() for c in selected}
    positions={c:0 for c in selected}; classes=[]; cursor=0
    replay_counts={c:0 for c in selected}
    schedule=np.empty((20,74,64),dtype=np.int64)
    for epoch in range(20):
        uniform=torch.randperm(len(labels),generator=uniform_generator).numpy()
        width=64 if arm=='C1' else 48
        schedule[epoch,:,:width]=uniform[:74*width].reshape(74,width)
        if arm=='C2':
            for step in range(74):
                for slot in range(16):
                    if cursor==len(classes):
                        classes=replay_generator.permutation(selected).tolist();cursor=0
                    class_id=classes[cursor];cursor+=1
                    if positions[class_id]==len(decks[class_id]):
                        decks[class_id]=replay_generator.permutation(pools[class_id]).tolist();positions[class_id]=0
                    index=decks[class_id][positions[class_id]];positions[class_id]+=1
                    schedule[epoch,step,48+slot]=index;replay_counts[class_id]+=1
    assert schedule.shape==(20,74,64)
    if arm=='C2':assert set(replay_counts.values())=={2368}
    return schedule,dict(selected_classes=selected,replay_per_class=replay_counts,
        uniform_exposures=94720 if arm=='C1' else 71040,replay_exposures=0 if arm=='C1' else 23680,
        uniform_rule='new private torch seed0 randperm each epoch, first74*width; shared permutations across arms',
        replay_rule='private NumPy seed0 generator: shuffled ten-class cycles carried across epochs; full within-class shuffled image decks')


class EpochBatches:
    def __init__(self,schedule):
        self.schedule=schedule;self.epoch=0
    def __iter__(self):
        return iter(self.schedule[self.epoch].tolist())
    def __len__(self):return 74
