"""Tests for image classification and preprocessing."""

import numpy as np
import pytest
from PIL import Image

from mylib.image_classifier import (
    predict_class,
    preprocess_image,
    resize_image,
)


class FakeSession:
    """Simulate an ONNX Runtime inference session."""

    def get_inputs(self):
        """Return the expected input name."""

        return [type("Input", (), {"name": "input"})()]

    def run(self, _outputs, inputs):
        """Return simulated predictions."""

        assert inputs["input"].shape == (1, 3, 224, 224)

        predictions = np.zeros((1, 37), dtype=np.float32)
        predictions[0, 8] = 1.0

        return [predictions]


def test_preprocess_image():
    image = Image.new("RGB", (100, 100))

    processed = preprocess_image(image)

    assert processed.shape == (1, 3, 224, 224)
    assert processed.dtype == np.float32
    assert processed.min() >= 0.0
    assert processed.max() <= 1.0


def test_predict_class():
    image = Image.new("RGB", (100, 100))
    session = FakeSession()

    class_labels = [
        "Abyssinian",
        "American Bulldog",
        "American Pit Bull Terrier",
        "Basset Hound",
        "Beagle",
        "Bengal",
        "Birman",
        "Bombay",
        "Boxer",
    ] + ["Other"] * 28

    prediction = predict_class(image, session, class_labels)

    assert prediction == "Boxer"


def test_resize_image():
    image = Image.new("RGB", (100, 100))

    resized = resize_image(image, 224, 224)

    assert resized.size == (224, 224)


def test_resize_image_invalid_dimensions():
    image = Image.new("RGB", (100, 100))

    with pytest.raises(ValueError):
        resize_image(image, 0, 224)
