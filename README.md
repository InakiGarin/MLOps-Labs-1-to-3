# MLOps Labs 1–3

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Framework](https://img.shields.io/badge/FastAPI-API-green)
![GUI](https://img.shields.io/badge/Gradio-Frontend-orange)
![Tests](https://img.shields.io/badge/Tests-12%20passed-success)
![CI](https://github.com/InakiGarin/MLOps-Labs-1-to-3/actions/workflows/CI.yml/badge.svg)

## Project Description

This repository contains the practical assignments for the **Machine Learning Operations (MLOps)** course.

The first two labs focus on implementing an image classification application and establishing a complete CI/CD pipeline using GitHub Actions, Docker, and Render.

The application provides four main components:

- **Machine Learning Logic:** randomly predicts whether an input image belongs to the `cat` or `dog` class and provides image resizing functionality.
- **Command-Line Interface (CLI):** allows users to interact with the application through terminal commands.
- **REST API:** provides HTTP endpoints using FastAPI to classify and resize images.
- **Graphical User Interface (GUI):** provides a web interface built with Gradio to upload images and obtain predictions through the REST API.

The classification model is intentionally a random baseline. Therefore, predictions are randomly selected from the available classes and are not based on an actual trained model.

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

## Usage

### Command-Line Interface

The CLI provides two commands.

**1. Predict the class of an image**

```bash
uv run python -m cli.cli predict test.jpg
```

Example output:

```text
Predicted class: cat
```

The prediction is randomly selected from the available classes (`cat` and `dog`).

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
| GET | `/health` | Checks whether the API is running |
| POST | `/predict` | Predicts the class of an uploaded image |
| POST | `/resize` | Resizes an uploaded image |

The `/predict` endpoint accepts an image file and returns a JSON response containing the predicted class.

The `/resize` endpoint accepts an image file and the desired width and height. It returns the resulting dimensions and a confirmation message.

### Graphical User Interface (Gradio)

The application also provides a web-based interface built with Gradio.

The GUI allows users to upload an image and obtain its predicted class by sending a request to the REST API.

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

The API will then be available at `http://localhost:8000`.

## Deployment

The application is deployed using [Render](https://render.com/).

It consists of two independent services:

| Component | Technology | Public URL |
|---|---|---|
| Backend | FastAPI | https://mlops-lab2-api-z7nm.onrender.com |
| Frontend | Gradio | https://mlops-lab2-gui-gpux.onrender.com |

The Gradio frontend communicates with the FastAPI backend through the `API_URL` environment variable.

Both services are deployed independently and use Render's deployment hooks to support automated deployments.

## Testing

The project uses **pytest** to test the application logic, CLI and API.

Run all tests:

```bash
make test
```

The test suite covers:

- Image classification and resizing logic.
- CLI commands and their outputs.
- API endpoints and HTTP responses.
- Invalid images and image dimensions.

Currently, the project contains 12 automated tests.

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
