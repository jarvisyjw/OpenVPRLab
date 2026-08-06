from pathlib import Path

import pytest

from scripts.setup_external_repos import replace_yaml_path


def test_replace_yaml_path_preserves_the_rest_of_the_config(tmp_path: Path) -> None:
    config_path = tmp_path / "pi3.yaml"
    original = """inherits: base.yaml

backbone:
  params:
    repo_path: external/Pi3
    model_id: yyfz233/Pi3
"""

    result = replace_yaml_path(
        original, "repo_path", tmp_path / "external path" / "Pi3", config_path
    )

    assert f'    repo_path: "{tmp_path.as_posix()}/external path/Pi3"' in result
    assert "    model_id: yyfz233/Pi3" in result


def test_replace_yaml_path_rejects_a_missing_key(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"

    with pytest.raises(RuntimeError, match="found 0"):
        replace_yaml_path("backbone: {}\n", "repo_path", tmp_path, config_path)
