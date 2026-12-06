"""Command-line interface for image classification."""

from pathlib import Path

import click
from PIL import Image

from mylib.image_classifier import (
    load_classifier,
    predict_class,
    resize_image,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model" / "model.onnx"
LABELS_PATH = ROOT_DIR / "model" / "class_labels.json"


@click.group()
def cli():
    """Command-line interface for image classification."""


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
def predict(image_path):
    """Predict the class of an image."""

    session, class_labels = load_classifier(MODEL_PATH, LABELS_PATH)

    with Image.open(image_path) as image:
        prediction = predict_class(image, session, class_labels)

    click.echo(f"Predicted class: {prediction}")


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--width", required=True, type=int)
@click.option("--height", required=True, type=int)
def resize(image_path, width, height):
    """Resize an image to the specified dimensions."""

    with Image.open(image_path) as image:
        resized = resize_image(image, width, height)
        output_path = f"resized_{width}x{height}.jpg"
        resized.save(output_path)

    click.echo(f"Resized image saved to: {output_path}")


if __name__ == "__main__":
    cli()
