"""FastAPI application for image classification and preprocessing."""

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.templating import Jinja2Templates
from PIL import Image

from mylib.image_classifier import load_classifier, predict_class, resize_image

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model" / "model.onnx"
LABELS_PATH = ROOT_DIR / "model" / "class_labels.json"
METADATA_PATH = ROOT_DIR / "model" / "metadata.json"


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the ONNX model and metadata when the API starts."""

    session, class_labels = load_classifier(MODEL_PATH, LABELS_PATH)

    application.state.session = session
    application.state.class_labels = class_labels

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        application.state.model_metadata = json.load(file)

    yield


app = FastAPI(
    title="Image Classification API",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory="templates")


@app.get("/")
def home(request: Request):
    """Render the API home page."""

    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={},
    )


@app.get("/health")
def health(request: Request):
    """Check whether the API and its model are ready."""

    return {
        "status": "ok",
        "model": request.app.state.model_metadata,
    }


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """Predict the class of an uploaded image."""

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        prediction = await run_in_threadpool(
            predict_class,
            image,
            request.app.state.session,
            request.app.state.class_labels,
        )

        return {"prediction": prediction}

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process image: {error}",
        ) from error


@app.post("/resize")
async def resize(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
):
    """Resize an uploaded image."""

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        resized = resize_image(image, width, height)

        return {
            "width": resized.width,
            "height": resized.height,
            "message": "Image resized successfully",
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process image: {error}",
        ) from error


if __name__ == "__main__":
    uvicorn.run(
        "api.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
