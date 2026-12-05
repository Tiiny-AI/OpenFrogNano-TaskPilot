"""Check meaningful user-facing failure boundaries without invoking a backend."""

import pytest

from taskpilot.cli import main


def test_valid_config_does_not_create_output_directories(tmp_path, capsys):
    run_root, dataset_root = tmp_path / "runs", tmp_path / "datasets"
    config = tmp_path / "workspace.toml"
    config.write_text(
        f'config_version = 1\n[paths]\nrun_root = "{run_root}"\ndataset_root = "{dataset_root}"\n'
    )
    assert main(["check-config", str(config)]) == 0
    assert "仅工作区字段" in capsys.readouterr().out
    assert not run_root.exists()
    assert not dataset_root.exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('config_version = 2\n[paths]\nrun_root = "/runs"\ndataset_root = "/datasets"', "config_version"),
        ('config_version = true\n[paths]\nrun_root = "/runs"\ndataset_root = "/datasets"', "config_version"),
        ('config_version = 1\n[paths]\nrun_root = "relative"\ndataset_root = "/datasets"', "绝对路径"),
        ('config_version = 1\n[paths]\nrun_root = "/data"\ndataset_root = "/data/published"', "必须分离"),
        ('config_version = 1\n[paths]\nrun_root = "/runs"', "缺少字段"),
        ('config_version = 1\n[paths]\nrun_root = "/runs"\ndataset_root = "/datasets"\nsecret = "unused"', "未知字段"),
        ("config_version = [", "无法读取 TOML"),
    ],
)
def test_invalid_configuration_returns_actionable_error(tmp_path, capsys, text, message):
    config = tmp_path / "workspace.toml"
    config.write_text(text)
    assert main(["check-config", str(config)]) == 2
    output = capsys.readouterr()
    assert message in output.err
    assert not output.out


def test_missing_file_is_reported_without_traceback(tmp_path, capsys):
    assert main(["check-config", str(tmp_path / "missing.toml")]) == 2
    assert "无法读取 TOML" in capsys.readouterr().err
