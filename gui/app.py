"""Gradio frontend for the image classification API."""

import os

import gradio as gr
import requests


API_URL = os.environ.get("API_URL", "http://localhost:8000")


def predict_image(image):
    """Send an image to the backend API and return its prediction."""
    if image is None:
        return "Please upload an image."

    try:
        with open(image, "rb") as image_file:
            response = requests.post(
                f"{API_URL}/predict",
                files={
                    "file": (os.path.basename(image), image_file)
                },
                timeout=90,
            )

        response.raise_for_status()

        result = response.json()
        return result["prediction"]

    except requests.RequestException as error:
        return f"Error connecting to the API: {error}"


demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="filepath", label="Upload an image"),
    outputs=gr.Textbox(label="Predicted class"),
    title="Image Classification",
    description="Upload an image to classify it into one of 37 cat and dog breeds.",
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
