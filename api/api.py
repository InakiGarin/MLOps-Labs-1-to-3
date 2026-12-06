"""FastAPI application for image classification and preprocessing."""

import io

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.templating import Jinja2Templates
from PIL import Image

from mylib.image_classifier import predict_class, resize_image

app = FastAPI(title="Image Classification API")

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
def health():
    """Check whether the API is running."""
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict the class of an uploaded image."""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        prediction = predict_class(image)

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

        output = io.BytesIO()
        resized.save(output, format="JPEG")
        output.seek(0)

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
