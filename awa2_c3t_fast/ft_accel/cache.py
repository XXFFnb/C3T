"""Original FP32 canonical-view cache with exact pinned DINO resource access."""
from .resources import install


def main():
    install()
    from ..cache import main as original
    original()


if __name__ == '__main__':
    main()
