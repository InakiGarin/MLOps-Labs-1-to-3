"""Select, evaluate and export the best registered model."""

import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import onnxruntime as ort
import torch
from mlflow import MlflowClient

from training.prepare_data import download_dataset
from training.train import MODEL_NAME, evaluate, create_data_loaders


MODEL_DIR = Path("model")
ONNX_PATH = MODEL_DIR / "model.onnx"
LABELS_PATH = MODEL_DIR / "class_labels.json"
METADATA_PATH = MODEL_DIR / "metadata.json"

SEED = 42
BATCH_SIZE = 32


def select_best_model(client):
    """Select the READY model with the highest validation accuracy."""

    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    ready_versions = [
        version for version in versions
        if version.status == "READY"
    ]

    candidates = []

    for version in ready_versions:
        run = client.get_run(version.run_id)
        accuracy = run.data.metrics.get("val_accuracy")

        if accuracy is not None:
            candidates.append((version, accuracy))

    if not candidates:
        raise RuntimeError("No READY models with validation metrics.")

    best_version, best_accuracy = max(
        candidates,
        key=lambda item: item[1],
    )

    print(f"Selected version: {best_version.version}")
    print(f"Validation accuracy: {best_accuracy:.4f}")

    return best_version, best_accuracy


def evaluate_on_test(model, run_id, client):
    """Evaluate the selected model on the official test dataset."""

    _, _, test_dataset = download_dataset()

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
    )

    criterion = torch.nn.CrossEntropyLoss()

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        torch.device("cpu"),
    )

    client.log_metric(run_id, "test_loss", test_loss)
    client.log_metric(run_id, "test_accuracy", test_accuracy)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    return test_accuracy


def export_onnx(model):
    """Export the PyTorch model to ONNX format."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model,
        (dummy_input,),
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
        external_data=False,
        dynamo=False,
    )

    print(f"ONNX model exported to {ONNX_PATH}")


def validate_onnx(model):
    """Compare PyTorch and ONNX Runtime predictions."""

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2

    session = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    sample = torch.rand(1, 3, 224, 224)

    with torch.no_grad():
        pytorch_output = model(sample).numpy()

    onnx_output = session.run(
        None,
        {input_name: sample.numpy()},
    )[0]

    np.testing.assert_allclose(
        pytorch_output,
        onnx_output,
        rtol=1e-3,
        atol=1e-5,
    )

    print("ONNX validation successful: outputs match PyTorch.")


def save_class_labels(run_id):
    """Download and save the class labels of the selected model."""

    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="class_labels.json",
    )

    with open(local_path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    with open(LABELS_PATH, "w", encoding="utf-8") as file:
        json.dump(labels, file, indent=4)

    print(f"Class labels saved to {LABELS_PATH}")


def save_metadata(version, run_id, val_accuracy, test_accuracy):
    """Save metadata about the selected production model."""

    metadata = {
        "registered_model": MODEL_NAME,
        "version": version,
        "run_id": run_id,
        "val_accuracy": val_accuracy,
        "test_accuracy": test_accuracy,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Model metadata saved to {METADATA_PATH}")


def main():
    """Select, evaluate and export the best registered model."""

    mlflow.set_tracking_uri("databricks")

    client = MlflowClient()

    best_version, best_accuracy = select_best_model(client)

    model_uri = (
        f"models:/{MODEL_NAME}/{best_version.version}"
    )

    model = mlflow.pytorch.load_model(model_uri)

    model.to("cpu")
    model.eval()

    test_accuracy = evaluate_on_test(
        model,
        best_version.run_id,
        client,
    )

    export_onnx(model)
    validate_onnx(model)

    save_class_labels(best_version.run_id)

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        best_version.version,
    )

    save_metadata(
        best_version.version,
        best_version.run_id,
        best_accuracy,
        test_accuracy,
    )

    print("\nModel successfully prepared for production.")
    print(f"Champion version: {best_version.version}")


if __name__ == "__main__":
    main()
