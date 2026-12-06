"""Image classification and preprocessing logic using ONNX Runtime."""

import json

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGE_SIZE = 224


def load_classifier(model_path, labels_path):
    """Load the ONNX model and its class labels."""

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2

    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    with open(labels_path, "r", encoding="utf-8") as file:
        labels_data = json.load(file)

    class_labels = labels_data["class_names"]

    return session, class_labels


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess an RGB image for the ONNX model."""

    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image_array = np.asarray(image, dtype=np.float32) / 255.0

    image_array = np.transpose(image_array, (2, 0, 1))
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def predict_class(
    image: Image.Image,
    session,
    class_labels: list[str],
) -> str:
    """Predict the class of an image using an ONNX Runtime session."""

    input_name = session.get_inputs()[0].name
    input_data = preprocess_image(image)

    predictions = session.run(
        None,
        {input_name: input_data},
    )[0]

    predicted_index = int(np.argmax(predictions, axis=1)[0])

    return class_labels[predicted_index]


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """
    Resize an image to the specified dimensions.

    Raises:
        ValueError: If width or height is not positive.
    """

    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers.")

    return image.resize((width, height))
