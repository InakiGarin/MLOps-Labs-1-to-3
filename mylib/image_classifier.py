"""Image classification and preprocessing logic."""

import random

from PIL import Image

CLASSES = ["cat", "dog"]


def predict_class(_image: Image.Image) -> str:
    """
    Randomly predicts the class of an image.

    The image is intentionally unused because this lab
    implements a random baseline classifier.

    Args:
        _image: Input image.

    Returns:
        Randomly selected class name.
    """
    return random.choice(CLASSES)


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """
    Resizes an image to the specified dimensions.

    Args:
        image: Input image.
        width: Desired width.
        height: Desired height.

    Returns:
        Resized image.

    Raises:
        ValueError: If width or height is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers.")

    return image.resize((width, height))
