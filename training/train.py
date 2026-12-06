"""Training and hyperparameter optimization for Oxford-IIIT Pet."""

import os
import random

import mlflow
import mlflow.pytorch
import optuna
import torch
import torch.nn as nn
from mlflow.models import infer_signature
from torch.utils.data import DataLoader

from training.model import create_model
from training.prepare_data import download_dataset


MODEL_NAME = "workspace.default.mobilenetv2_pet_classifier"
EXPERIMENT_NAME = "/Users/multimillonario90@gmail.com/mlops-lab3"
SEED = 42
N_TRIALS = 5
TUNING_EPOCHS = 3
FINAL_EPOCHS = 5


def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_data_loaders(train_dataset, val_dataset, batch_size, seed):
    """Create training and validation DataLoaders."""

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=2,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """Evaluate the model without updating its parameters."""

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def create_optimizer(model, config):
    """Create the optimizer selected in the configuration."""

    parameters = filter(
        lambda parameter: parameter.requires_grad,
        model.parameters(),
    )

    if config["optimizer"] == "Adam":
        return torch.optim.Adam(
            parameters,
            lr=config["learning_rate"],
        )

    if config["optimizer"] == "SGD":
        return torch.optim.SGD(
            parameters,
            lr=config["learning_rate"],
            momentum=0.9,
        )

    raise ValueError(f"Unknown optimizer: {config['optimizer']}")


def train_model(config, register_model=False, trial=None):
    """Train MobileNetV2 using the provided configuration."""

    seed = config["seed"]
    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Training device: {device}")

    with mlflow.start_run(
        run_name=config.get("run_name", "mobilenetv2-training"),
        nested=mlflow.active_run() is not None,
    ):
        mlflow.log_params({
            "model": "MobileNetV2",
            "loss": "CrossEntropyLoss",
            "dataset": "Oxford-IIIT Pet",
            "device": str(device),
            **{
                key: value
                for key, value in config.items()
                if key != "run_name"
            },
        })

        train_dataset, val_dataset, _ = download_dataset()

        train_loader, val_loader = create_data_loaders(
            train_dataset,
            val_dataset,
            config["batch_size"],
            seed,
        )

        model = create_model().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = create_optimizer(model, config)

        history = []

        for epoch in range(config["epochs"]):
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )

            val_loss, val_accuracy = evaluate(
                model, val_loader, criterion, device
            )

            metrics = {
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }

            history.append(metrics)

            mlflow.log_metrics(metrics, step=epoch + 1)

            print(
                f"Epoch {epoch + 1}/{config['epochs']} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_accuracy:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val acc: {val_accuracy:.4f}"
            )

            if trial is not None:
                trial.report(val_accuracy, step=epoch)

                if trial.should_prune():
                    raise optuna.TrialPruned()

        class_names = train_dataset.dataset.classes

        mlflow.log_dict(
            {"class_names": class_names},
            "class_labels.json",
        )

        if register_model:
            model = model.to("cpu")
            model.eval()

            input_example = torch.rand(1, 3, 224, 224)

            with torch.no_grad():
                output_example = model(input_example)

            signature = infer_signature(
                input_example.numpy(),
                output_example.numpy(),
            )

            mlflow.pytorch.log_model(
                pytorch_model=model,
                name="mobilenetv2",
                registered_model_name=MODEL_NAME,
                serialization_format="pickle",
                input_example=input_example.numpy(),
                signature=signature,
            )

            print(f"Model registered as: {MODEL_NAME}")

        return history[-1]["val_accuracy"], history


def objective(trial):
    """Optuna objective function."""

    config = {
        "seed": SEED,
        "batch_size": trial.suggest_categorical(
            "batch_size", [16, 32, 64]
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.0001, 0.01, log=True
        ),
        "optimizer": trial.suggest_categorical(
            "optimizer", ["Adam", "SGD"]
        ),
        "epochs": TUNING_EPOCHS,
    }

    val_accuracy, _ = train_model(
        config,
        register_model=False,
        trial=trial,
    )

    return val_accuracy


def optimize_hyperparameters():
    """Run Optuna search and register the best configuration."""

    sampler = optuna.samplers.TPESampler(seed=SEED)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=2,
        n_warmup_steps=1,
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    with mlflow.start_run(run_name="mobilenetv2-optuna-study"):
        mlflow.log_params({
            "search_algorithm": "TPESampler",
            "pruner": "MedianPruner",
            "n_trials": N_TRIALS,
            "tuning_epochs": TUNING_EPOCHS,
            "seed": SEED,
        })

        study.optimize(objective, n_trials=N_TRIALS)

        print("\nBest trial:")
        print(f"Validation accuracy: {study.best_value:.4f}")
        print(f"Parameters: {study.best_params}")

        mlflow.log_metric(
            "best_val_accuracy",
            study.best_value,
        )

        mlflow.log_params({
            f"best_{key}": value
            for key, value in study.best_params.items()
        })

        trials_csv = study.trials_dataframe().to_csv(index=False)
        mlflow.log_text(trials_csv, "optuna_trials.csv")

        best_config = {
            "seed": SEED,
            **study.best_params,
            "epochs": FINAL_EPOCHS,
        }

        print("\nTraining the best configuration...")

        train_model(
            best_config,
            register_model=True,
        )


if __name__ == "__main__":
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "databricks")
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    optimize_hyperparameters()
