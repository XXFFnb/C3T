"""CPU-only exact-pixel check on synthetic RGB/L/RGBA and extreme image shapes."""
import os
from pathlib import Path


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms as T
    from .data import CropFirst
    from .run import code_identity
    from ..common import atomic_json
    torch.set_num_threads(1)
    original = T.Compose([T.ColorJitter(brightness=32/255, saturation=(.5, 1.5)),
        T.RandomResizedCrop(299), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([.5]*3, [2]*3)])
    optimized = CropFirst(original)
    rng = np.random.default_rng(421)
    checked = 0
    for height, width in [(23, 17), (299, 299), (721, 1024), (91, 801), (813, 87)]:
        for channels in (1, 3, 4):
            pixels = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
            image = Image.fromarray(pixels[..., 0] if channels == 1 else pixels).convert('RGB')
            for seed in (0, 1, 173, 2147483647, 2**60+173):
                torch.random.default_generator.manual_seed(seed)
                expected = original(image)
                after_original = torch.random.get_rng_state()
                torch.random.default_generator.manual_seed(seed)
                actual = optimized(image)
                assert torch.equal(expected, actual), (height, width, channels, seed)
                assert torch.equal(after_original, torch.random.get_rng_state())
                checked += 1
    assert not torch.cuda.is_initialized()
    out = Path(__file__).resolve().parent/'checks'
    out.mkdir(exist_ok=True)
    atomic_json(out/'CPU_REPORT.json', dict(status='PASS_EXACT_CROP_FIRST_PIXELS_AND_RNG',
        source=code_identity(), synthetic_view_pairs=checked, actual_images_read=0,
        exact_float32_pixels=True, exact_post_transform_CPU_RNG=True, CUDA_initialized=False))
    print('CROP_FIRST_CPU_PASS', checked, 'exact synthetic view pairs and RNG states', flush=True)


if __name__ == '__main__':
    main()
