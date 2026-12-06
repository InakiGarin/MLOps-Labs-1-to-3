from click.testing import CliRunner
from PIL import Image

from cli.cli import cli


def test_predict_command(tmp_path):
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (100, 100)).save(image_path)

    runner = CliRunner()
    result = runner.invoke(cli, ["predict", str(image_path)])

    assert result.exit_code == 0
    assert "Predicted class:" in result.output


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
