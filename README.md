# MLOps Labs 1–3

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Framework](https://img.shields.io/badge/FastAPI-API-green)
![Tests](https://img.shields.io/badge/Tests-12%20passed-success)
![CI](https://github.com/InakiGarin/MLOps-Labs-1-to-3/actions/workflows/CI.yml/badge.svg)

## Project Description

This repository contains the practical assignments for the **Machine Learning Operations (MLOps)** course.

The first lab focuses on implementing a simple image classification application and establishing a Continuous Integration (CI) workflow using GitHub Actions.

The application provides three main components:

- **Machine Learning Logic:** randomly predicts whether an input image belongs to the `cat` or `dog` class and provides image resizing functionality.
- **Command-Line Interface (CLI):** allows users to interact with the application through terminal commands.
- **REST API:** provides HTTP endpoints using FastAPI to classify and resize images.

The classification model is intentionally a random baseline for this first lab.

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
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- GNU Make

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
| `make test` | Runs the test suite |
| `make refactor` | Formats and lints the code |
| `make all` | Runs installation, formatting checks, linting and tests |
| `make run-api` | Starts the FastAPI server |

To execute all quality checks:

```bash
make all
```

## Continuous Integration

The project uses **GitHub Actions** to automate code quality checks and testing.

The CI workflow is triggered by repository pushes and pull requests to the `main` branch. It executes the following steps:

1. Checks out the repository.
2. Installs uv.
3. Sets up Python 3.13.
4. Installs project dependencies.
5. Checks code formatting using Black.
6. Analyzes code quality using Pylint.
7. Runs automated tests using pytest.

The workflow status is displayed in the badge at the top of this README.

## Author

**Iñaki Garatea Larrayoz**

Universidad Pública de Navarra (UPNA)

Machine Learning Operations (MLOps)
