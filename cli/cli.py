"""Command-line interface for image classification."""

import click
from PIL import Image

from mylib.image_classifier import predict_class, resize_image


@click.group()
def cli():
    """Command-line interface for image classification."""


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
def predict(image_path):
    """Predict the class of an image."""
    with Image.open(image_path) as image:
        prediction = predict_class(image)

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
