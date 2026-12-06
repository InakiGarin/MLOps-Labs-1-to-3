import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app


@pytest.fixture
def client():
    return TestClient(app)


def create_test_image():
    """Creates an image in memory and returns its JPEG bytes."""
    image = Image.new("RGB", (100, 100))

    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    return image_bytes


def test_home(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "Image Classification API" in response.text


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client):
    image_bytes = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] in ["cat", "dog"]


def test_predict_invalid_image(client):
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"invalid image", "text/plain")},
    )

    assert response.status_code == 400


def test_resize(client):
    image_bytes = create_test_image()

    response = client.post(
        "/resize",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        data={"width": "224", "height": "224"},
    )

    assert response.status_code == 200
    assert response.json()["width"] == 224
    assert response.json()["height"] == 224
    assert response.json()["message"] == "Image resized successfully"


def test_resize_invalid_dimensions(client):
    image_bytes = create_test_image()

    response = client.post(
        "/resize",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        data={"width": "0", "height": "224"},
    )

    assert response.status_code == 400


def test_resize_invalid_image(client):
    response = client.post(
        "/resize",
        files={"file": ("test.txt", b"invalid image", "text/plain")},
        data={"width": "224", "height": "224"},
    )

    assert response.status_code == 400
