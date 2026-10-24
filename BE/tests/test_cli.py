import json

from typer.testing import CliRunner

from mediscan.cli import app

runner = CliRunner()


def test_help_lists_commands():
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    for cmd in ("train", "eval", "thresholds", "predict", "promote", "doctor", "data", "config"):
        assert cmd in res.output


def test_config_shows_run037_recipe():
    res = runner.invoke(app, ["config", "experiment=convnextv2_tiny_run037"])
    assert res.exit_code == 0, res.output
    hparams = json.loads(res.output.split("# resolved hyperparameters", 1)[1])
    assert hparams["num_epochs"] == 20 and hparams["batch_size"] == 32
    assert abs(hparams["lr_backbone"] - 1.5e-5) < 1e-12


def test_eval_test_requires_final():
    res = runner.invoke(app, ["eval", "--split", "test"])
    assert res.exit_code == 2
    assert "final" in res.output


def test_thresholds_requires_exactly_one_target():
    res = runner.invoke(app, ["thresholds"])
    assert res.exit_code != 0


def test_bad_experiment_fails():
    res = runner.invoke(app, ["config", "experiment=nope"])
    assert res.exit_code != 0
