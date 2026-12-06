from PIL import Image
import pytest

from mylib.image_classifier import predict_class, resize_image, CLASSES


def test_predict_class():
    image = Image.new("RGB", (100, 100))

    prediction = predict_class(image)

    assert prediction in CLASSES


def test_resize_image():
    image = Image.new("RGB", (100, 100))

    resized = resize_image(image, 224, 224)

    assert resized.size == (224, 224)


def test_resize_image_invalid_dimensions():
    image = Image.new("RGB", (100, 100))

    with pytest.raises(ValueError):
        resize_image(image, 0, 224)
