"""Stateless original views and committed (not prefetched) sampler progress."""
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from .common import require


def view_seed(epoch, index):
    return int.from_bytes(hashlib.sha256(f'awa2-stagea0:{epoch}:{index}'.encode()).digest()[:8], 'big') % 2**63


class StageAImages(Dataset):
    def __init__(self, rows, contract, knn):
        from torchvision import transforms as T
        self.rows, self.contract, self.knn = rows, contract, knn
        self.transform = T.Compose([T.ColorJitter(brightness=32/255, saturation=(.5, 1.5)),
            T.RandomResizedCrop(299), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([.5]*3, [2]*3)])
        require(contract['legal'][knn['global_indices']].all(), 'non-L neighbor')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        from PIL import Image
        epoch, i = key  # Explicit key survives persistent-worker dataset copies.
        seed = view_seed(epoch, i)
        with Image.open(self.rows[i]['path']) as image:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                x = self.transform(image.convert('RGB'))
        c, knn = self.contract, self.knn
        targets = c['targets'][knn['global_indices'][i]]
        require(np.isfinite(targets).all(), 'non-L neighbor targets')
        return (x, int(c['labels'][i]), torch.from_numpy(c['targets'][i].copy()), bool(c['legal'][i]),
                torch.from_numpy(targets.copy()), torch.from_numpy(knn['normalized_weights'][i].copy()), i, seed)


class CommittedSampler(Sampler):
    def __init__(self, schedule, batch_size=64, drop_last=True):
        self.schedule, self.batch_size, self.drop_last = schedule, batch_size, drop_last
        self.schedule_sha256 = hashlib.sha256(schedule.tobytes()).hexdigest()
        self.epoch, self.batch = 1, 0

    @property
    def steps(self):
        n = self.schedule.shape[1]
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # DataLoader may eagerly consume this generator. Only commit() advances state.
        epoch, start = self.epoch, self.batch
        for batch in range(start, self.steps):
            values = self.schedule[epoch-1, batch*self.batch_size:(batch+1)*self.batch_size]
            yield [(epoch, int(i)) for i in values]

    def __len__(self):
        return self.steps - self.batch

    def commit(self):
        self.batch += 1
        require(self.batch <= self.steps, 'sampler consumed too many updates')

    def next_epoch(self):
        require(self.batch == self.steps, 'incomplete epoch')
        self.epoch += 1
        self.batch = 0

    def state_dict(self):
        return dict(epoch=self.epoch, next_batch=self.batch, steps=self.steps,
                    batch_size=self.batch_size, drop_last=self.drop_last, schedule_sha256=self.schedule_sha256)

    def load_state_dict(self, state):
        for name in ('steps', 'batch_size', 'drop_last', 'schedule_sha256'):
            require(state[name] == getattr(self, name), 'sampler configuration mismatch')
        self.epoch, self.batch = state['epoch'], state['next_batch']
        require(1 <= self.epoch <= len(self.schedule)+1 and 0 <= self.batch <= self.steps,
                'invalid committed cursor')


def worker_init(worker_id):
    torch.set_num_threads(1)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    data = torch.utils.data.get_worker_info().dataset
    if getattr(data, 'guard_spec', None):
        from .guard import install_worker_guard
        install_worker_guard(data.guard_spec, worker_id)


def loader_for(dataset, sampler, options, generator):
    workers = options['num_workers']
    require(workers >= 0 and options['prefetch_factor'] >= 1, 'invalid loader settings')
    kwargs = dict(dataset=dataset, batch_sampler=sampler, num_workers=workers,
                  pin_memory=options['pin_memory'], generator=generator,
                  worker_init_fn=worker_init)
    if workers:
        kwargs.update(persistent_workers=options['persistent_workers'],
                      prefetch_factor=options['prefetch_factor'], multiprocessing_context='spawn',timeout=60)
    return DataLoader(**kwargs)


def schedule_for(count, epochs, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(count, generator=gen) for _ in range(epochs)]).numpy()


def loader_options(parser):
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--persistent-workers', action=__import__('argparse').BooleanOptionalAction, default=True)
    parser.add_argument('--pin-memory', action=__import__('argparse').BooleanOptionalAction, default=True)
    parser.add_argument('--prefetch-factor', type=int, default=2)


def options_from(args):
    return {k: getattr(args, k) for k in ('num_workers', 'persistent_workers', 'pin_memory', 'prefetch_factor')}


def to_device(batch, device):
    return tuple(v.to(device, non_blocking=True) for v in batch[:6])


def flip_for(seed, epoch, index, count=29773):
    # Exact existing CUB view_seed arithmetic, with AwA2 TRAIN count and the
    # predeclared AwA2 offset. Secondary view is view1, torch.rand(1)<.5.
    value = int((240037 + seed*10000019 + (((epoch-1)*count+index)*2+1)) % 2**32)
    gen = torch.Generator().manual_seed(value)
    return int(torch.rand(1, generator=gen) < .5)


def ft_schedule(count, epochs, seed):
    # Existing CUB no-replacement schedule generation, not a new RNG family.
    rng = np.random.RandomState(120031+seed)
    return np.stack([rng.permutation(count) for _ in range(epochs)]).astype(np.int64)


def canonical_views(path):
    from PIL import Image
    from torchvision import transforms as T
    from torchvision.transforms import functional as TF
    with Image.open(path) as source:
        crop = TF.center_crop(source.convert('RGB'), [299, 299])
        views = [crop, TF.hflip(crop)]
        primary = T.Compose([T.ToTensor(), T.Normalize([.5]*3, [2]*3)])
        dino = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                          T.ToTensor(), T.Normalize([.485,.456,.406], [.229,.224,.225])])
        return torch.stack([primary(x) for x in views]), torch.stack([dino(x) for x in views])


def canonical_primary(path):
    """Final VAL needs one GT-free center crop, not an unused second flip."""
    from PIL import Image
    from torchvision import transforms as T
    from torchvision.transforms import functional as TF
    with Image.open(path) as source:
        crop = TF.center_crop(source.convert('RGB'),[299,299])
        primary = T.Compose([T.ToTensor(),T.Normalize([.5]*3,[2]*3)])
        dino = T.Compose([T.Resize((224,224),interpolation=T.InterpolationMode.BICUBIC,antialias=True),
                          T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
        return primary(crop),dino(crop)


class FeatureImages(Dataset):
    """Deterministic canonical TRAIN views, guarded spawn/prefetch friendly."""
    def __init__(self,rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        primary,dino = canonical_views(self.rows[index]['path'])
        return index,primary,dino


class IPCTensorFixture(Dataset):
    """CPU transport-only regression fixture; no real image, model or label I/O."""
    def __len__(self):
        return 8

    def __getitem__(self,index):
        from multiprocessing import util
        return index,torch.arange(128,dtype=torch.float32)+index,util.get_temp_dir()


class CacheRows(Dataset):
    def __init__(self, directory, contract, seed):
        self.directory, self.contract, self.seed = str(directory), contract, seed
        self.pool = self.dino = None

    def __len__(self):
        return len(self.contract['labels'])

    def __getstate__(self):
        state = self.__dict__.copy()
        state['pool'] = state['dino'] = None
        return state

    def __getitem__(self, key):
        epoch, i = key
        if self.pool is None:
            self.pool = np.load(Path(self.directory)/'pool.npy', mmap_mode='r', allow_pickle=False)
            self.dino = np.load(Path(self.directory)/'dino.npy', mmap_mode='r', allow_pickle=False)
        flip = flip_for(self.seed, epoch, i, len(self))
        c = self.contract
        return (torch.from_numpy(self.pool[i, [0, flip]].copy()),
                torch.from_numpy(self.dino[i, [0, flip]].copy()), int(c['labels'][i]),
                torch.from_numpy(c['targets'][i].copy()), bool(c['legal'][i]), i, flip)
