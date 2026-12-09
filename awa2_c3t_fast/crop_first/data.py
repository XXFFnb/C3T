from torchvision import transforms as T
from torchvision.transforms import functional as F
from ..common import require
from ..data import StageAImages as OriginalStageAImages


class CropFirst:
    def __init__(self, original):
        self.color, self.crop = original.transforms[:2]
        require(type(self.color) is T.ColorJitter and type(self.crop) is T.RandomResizedCrop
                and self.color.contrast is None and self.color.hue is None,
                'only original pointwise brightness/saturation jitter can move after crop')
        self.tail = T.Compose(original.transforms[2:])

    def __call__(self, image):
        # Draw the exact original ColorJitter random values before the crop RNG.
        # Brightness and saturation are pointwise PIL operations. Cropping their
        # result equals applying them to the cropped RGB pixels. Resize remains
        # AFTER color jitter, preserving its integer rounding and clipping.
        order, brightness, contrast, saturation, hue = T.ColorJitter.get_params(
            self.color.brightness, self.color.contrast, self.color.saturation, self.color.hue)
        i, j, height, width = T.RandomResizedCrop.get_params(image, self.crop.scale, self.crop.ratio)
        image = F.crop(image, i, j, height, width)
        for index in order:
            if index == 0 and brightness is not None:
                image = F.adjust_brightness(image, brightness)
            elif index == 2 and saturation is not None:
                image = F.adjust_saturation(image, saturation)
        image = F.resize(image, self.crop.size, self.crop.interpolation, antialias=self.crop.antialias)
        return self.tail(image)


class StageAImages(OriginalStageAImages):
    def __init__(self, rows, contract, knn):
        super().__init__(rows, contract, knn)
        self.transform = CropFirst(self.transform)
