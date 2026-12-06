"""Tests for the command-line interface."""

import numpy as np
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli


class FakeSession:
    """Simulate an ONNX Runtime session."""

    def get_inputs(self):
        """Return the expected input name."""

        return [type("Input", (), {"name": "input"})()]

    def run(self, _outputs, inputs):
        """Return simulated predictions."""

        assert inputs["input"].shape == (1, 3, 224, 224)

        predictions = np.zeros((1, 37), dtype=np.float32)
        predictions[0, 8] = 1.0

        return [predictions]


def test_predict_command(tmp_path, monkeypatch):
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (100, 100)).save(image_path)

    class_labels = ["Other"] * 37
    class_labels[8] = "Boxer"

    monkeypatch.setattr(
        "cli.cli.load_classifier",
        lambda *_args: (FakeSession(), class_labels),
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["predict", str(image_path)])

    assert result.exit_code == 0
    assert "Predicted class: Boxer" in result.output


def test_resize_command(tmp_path, monkeypatch):
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (100, 100)).save(image_path)

    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["resize", str(image_path), "--width", "224", "--height", "224"],
    )

    assert result.exit_code == 0
    assert (tmp_path / "resized_224x224.jpg").exists()
