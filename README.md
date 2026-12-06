# MLOps Labs 1–3

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Framework](https://img.shields.io/badge/FastAPI-API-green)
![GUI](https://img.shields.io/badge/Gradio-Frontend-orange)
![Model](https://img.shields.io/badge/Model-MobileNetV2-blue)
![ONNX](https://img.shields.io/badge/Inference-ONNX-purple)
![Tests](https://img.shields.io/badge/Tests-13%20passed-success)
![CI](https://github.com/InakiGarin/MLOps-Labs-1-to-3/actions/workflows/CI.yml/badge.svg)

## Project Description

This repository contains the practical assignments for the **Machine Learning Operations (MLOps)** course.

The project evolves from a basic image classification application into a complete machine learning application with model training, experiment tracking, model optimization, ONNX inference and automated deployment.

The application provides four main components:

- **Machine Learning Logic:** performs image preprocessing and classification using a trained MobileNetV2 model exported to ONNX. It also provides image resizing functionality.
- **Command-Line Interface (CLI):** allows users to classify and resize images through terminal commands.
- **REST API:** provides HTTP endpoints using FastAPI to classify and resize images.
- **Graphical User Interface (GUI):** provides a web interface built with Gradio to upload images and obtain predictions through the REST API.

The image classification task uses the **Oxford-IIIT Pet Dataset**, containing 37 categories of cats and dogs.

## Project Structure

```text
MLOps-Labs-1-to-3/
│
├── .github/
│   └── workflows/
│       └── CI.yml
│
├── api/
│   ├── __init__.py
│   └── api.py
│
├── cli/
│   ├── __init__.py
│   └── cli.py
│
├── gui/
│   ├── app.py
│   └── requirements.txt
│
├── model/
│   ├── class_labels.json
│   ├── metadata.json
│   └── model.onnx
│
├── mylib/
│   ├── __init__.py
│   └── image_classifier.py
│
├── templates/
│   └── home.html
│
├── tests/
│   ├── test_api.py
│   ├── test_cli.py
│   └── test_image_classifier.py
│
├── training/
│   ├── __init__.py
│   ├── model.py
│   ├── prepare_data.py
│   ├── select_model.py
│   └── train.py
│
├── .env.example
├── .python-version
├── .gitignore
├── Dockerfile
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- GNU Make
- Docker (for containerization)

Training additionally requires the dependencies defined in the `train` dependency group.

## Installation

Clone the repository:

```bash
git clone https://github.com/InakiGarin/MLOps-Labs-1-to-3.git
cd MLOps-Labs-1-to-3
```

Install the project dependencies:

```bash
uv sync --locked
```

The project uses `uv` to manage dependencies and the virtual environment.

## Lab 3: Model Training and Experiment Tracking

### Dataset

The project uses the **Oxford-IIIT Pet Dataset**, which contains images belonging to 37 different cat and dog breeds.

The dataset is divided into training, validation and test sets. The training and validation sets are created from the official training data, while the official test set is kept separate for final evaluation.

### Transfer Learning

A pretrained **MobileNetV2** model with ImageNet weights is used as the starting point.

The feature extraction layers are frozen and the final classification layer is replaced to predict the 37 pet categories.

The images are resized to 224 × 224 pixels and normalized using ImageNet mean and standard deviation.

### Experiment Tracking with MLflow

MLflow is used to track training experiments, record hyperparameters and metrics, and register trained models.

The experiments are stored in a Databricks-hosted MLflow tracking server.

The tracked information includes:

- Model hyperparameters.
- Training and validation metrics.
- Experiment runs.
- Registered model versions.

### Hyperparameter Optimization with Optuna

Optuna is used to optimize the model's training hyperparameters.

The optimization explores different configurations, including:

- Optimizer.
- Learning rate.
- Batch size.

The best configuration is retrained and registered in MLflow.

### Model Selection and Evaluation

The best registered model is selected based on validation accuracy.

The selected model is evaluated on the official test set.

The final selected model achieved:

| Metric | Result |
|---|---:|
| Validation accuracy | 86.96% |
| Test accuracy | 85.58% |

The selected model is registered as version 2 and assigned the `champion` alias.

### ONNX Export

The selected model is exported to ONNX format using opset version 18.

The exported model is validated by comparing its predictions with the original PyTorch model using `numpy.testing.assert_allclose`.

The following artifacts are saved in the `model/` directory:

- `model.onnx`: exported model used for production inference.
- `class_labels.json`: mapping of output indices to class names.
- `metadata.json`: information about the selected model and evaluation metrics.

## Model Training

Training dependencies can be installed using:

```bash
uv sync --group train
```

The training process uses Databricks as the remote MLflow tracking server.

Create a `.env` file using `.env.example` as a reference and configure the required Databricks credentials:

```dotenv
MLFLOW_TRACKING_URI=databricks
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=your-token-here
```

The `.env` file must not be committed to the repository.

Training and model selection are implemented in:

- `training/prepare_data.py`
- `training/model.py`
- `training/train.py`
- `training/select_model.py`

## Usage

### Command-Line Interface

The CLI provides two commands.

**1. Predict the class of an image**

```bash
uv run python -m cli.cli predict test.jpg
```

Example output:

```text
Predicted class: Boxer
```

The prediction corresponds to one of the 37 categories in the Oxford-IIIT Pet Dataset.

**2. Resize an image**

```bash
uv run python -m cli.cli resize test.jpg --width 224 --height 224
```

The resized image is saved in the current directory.

### REST API

Start the API server:

```bash
uv run python -m api.api
```

The API will be available at:

```text
http://localhost:8000
```

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

#### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Displays the application home page |
| GET | `/health` | Checks API status and returns model metadata |
| POST | `/predict` | Predicts the class of an uploaded image |
| POST | `/resize` | Resizes an uploaded image |

The `/predict` endpoint accepts an image file and returns a JSON response containing the predicted class.

Example:

```json
{
  "prediction": "Boxer"
}
```

The `/resize` endpoint accepts an image file and the desired width and height. It returns the resulting dimensions and a confirmation message.

The ONNX model is loaded once when the FastAPI application starts, using its lifespan mechanism. Predictions are executed using ONNX Runtime.

### Graphical User Interface (Gradio)

The application also provides a web-based interface built with Gradio.

The GUI allows users to upload an image and obtain its predicted breed by sending a request to the REST API.

To run the GUI locally, first install its dependencies:

```bash
pip install -r gui/requirements.txt
```

Make sure the REST API is running, then start the GUI:

```bash
API_URL=http://localhost:8000 python gui/app.py
```

The Gradio interface will be available at:

```text
http://localhost:7860
```

The API URL is configured through the `API_URL` environment variable.

## Docker

The application is containerized using Docker.

The Docker image is available on Docker Hub:

**Image:** `inakigarin/mlops-lab2:latest`

To build the image locally:

```bash
docker build -t inakigarin/mlops-lab2:latest .
```

To run the container:

```bash
docker run -p 8000:8000 inakigarin/mlops-lab2:latest
```

The API will then be available at:

```text
http://localhost:8000
```

The Docker image includes the ONNX model and its associated metadata, allowing the application to perform inference without requiring PyTorch in the production environment.

## Deployment

The application is deployed using [Render](https://render.com/).

It consists of two independent services:

| Component | Technology | Public URL |
|---|---|---|
| Backend | FastAPI | https://mlops-lab2-api-z7nm.onrender.com |
| Frontend | Gradio | https://mlops-lab2-gui-gpux.onrender.com |

The Gradio frontend communicates with the FastAPI backend through the `API_URL` environment variable.

Both services are deployed independently and use Render deployment hooks to support automated deployments.

## Testing

The project uses **pytest** to test the application logic, CLI and API.

Run all tests:

```bash
make test
```

The test suite covers:

- Image preprocessing and classification.
- ONNX Runtime inference.
- CLI commands and their outputs.
- API endpoints and HTTP responses.
- Model loading and health checks.
- Invalid images and image dimensions.
- Image resizing functionality.

The project currently contains **13 automated tests**, all passing.

## Code Quality and Development

A Makefile is provided to simplify common development tasks.

| Command | Description |
|---|---|
| `make install` | Installs project dependencies |
| `make lint` | Runs Pylint |
| `make format` | Formats the code using Black |
| `make format-check` | Checks code formatting without modifying files |
| `make refactor` | Formats and lints the code |
| `make test` | Runs the test suite |
| `make all` | Runs installation, formatting checks, linting and tests |
| `make run-api` | Starts the FastAPI server |

To execute all quality checks:

```bash
make all
```

The project passes Black formatting checks, achieves a Pylint score of 10/10 and passes all 13 automated tests.

## Continuous Integration and Continuous Deployment (CI/CD)

The project uses **GitHub Actions** to automate code quality checks, testing, Docker image publishing and application deployment.

The workflow is triggered by pushes and pull requests to the `main` branch.

It consists of four jobs:

1. **build:** checks out the repository, installs dependencies, checks code formatting using Black, analyzes code quality using Pylint and runs automated tests using pytest.
2. **docker:** builds the Docker image, performs a smoke test of the API and publishes the image to Docker Hub when changes are pushed to `main`.
3. **deploy-backend:** triggers the deployment of the FastAPI backend on Render after the Docker image has been successfully published.
4. **deploy-gui:** triggers the deployment of the Gradio frontend on Render after the backend deployment has completed successfully.

Deployment jobs only run on pushes to the `main` branch. Pull requests execute the build and Docker validation stages without deploying the application.

GitHub repository secrets are used to securely store Docker Hub credentials and Render deployment hook URLs.

The workflow status is displayed in the badge at the top of this README.

## Author

**Iñaki Garatea Larrayoz**

Universidad Pública de Navarra (UPNA)

Machine Learning Operations (MLOps)
