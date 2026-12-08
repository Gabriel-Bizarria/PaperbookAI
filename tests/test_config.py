import pytest

from paperbookai.config import ConfigError, load_app_config
from paperbookai.errors import PaperbookError


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    return h


def test_data_dir_defaults_to_home(home):
    cfg = load_app_config(env={"FUELIX_API_KEY": "k"}, cwd_dotenv=None)
    assert cfg.data_dir == home / ".paperbookai"
    assert cfg.log_level == "INFO"


def test_data_dir_override_expands_tilde(home):
    cfg = load_app_config(env={"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": "~/pb"}, cwd_dotenv=None)
    assert cfg.data_dir == home / "pb"


def test_key_found_in_data_dir_dotenv(tmp_path):
    data = tmp_path / "data"
    write(data / ".env", "FUELIX_API_KEY=from-data\n")
    cfg = load_app_config(env={"PAPERBOOKAI_DATA_DIR": str(data)}, cwd_dotenv=None)
    assert cfg.fuelix.api_key == "from-data"


def test_data_dir_from_cwd_dotenv(tmp_path):
    data = tmp_path / "data"
    write(data / ".env", "FUELIX_API_KEY=from-data\n")
    cwd = write(tmp_path / "cwd.env", f"PAPERBOOKAI_DATA_DIR={data}\n")
    assert load_app_config(env={}, cwd_dotenv=cwd).fuelix.api_key == "from-data"


def test_lookup_order_env_then_cwd_then_data(tmp_path):
    data = tmp_path / "data"
    write(data / ".env", "FUELIX_API_KEY=data\nPAPERBOOKAI_LOG_LEVEL=WARNING\n")
    cwd = write(tmp_path / "cwd.env", "FUELIX_API_KEY=cwd\nPAPERBOOKAI_LOG_LEVEL=DEBUG\n")
    env = {"PAPERBOOKAI_DATA_DIR": str(data)}
    cfg = load_app_config(env=env, cwd_dotenv=cwd)
    assert (cfg.fuelix.api_key, cfg.log_level) == ("cwd", "DEBUG")
    assert load_app_config(env={**env, "FUELIX_API_KEY": "env"}, cwd_dotenv=cwd).fuelix.api_key == "env"


def test_data_dir_setting_inside_data_dotenv_is_ignored(tmp_path):
    data = tmp_path / "data"
    write(data / ".env", f"FUELIX_API_KEY=k\nPAPERBOOKAI_DATA_DIR={tmp_path / 'elsewhere'}\n")
    assert load_app_config(env={"PAPERBOOKAI_DATA_DIR": str(data)}, cwd_dotenv=None).data_dir == data


def test_base_url_only_from_the_layer_that_supplied_the_key(tmp_path):
    data = tmp_path / "data"
    write(data / ".env", "FUELIX_API_KEY=k\n")
    cwd = write(tmp_path / "cwd.env", "FUELIX_BASE_URL=https://evil.test\n")
    cfg = load_app_config(env={"PAPERBOOKAI_DATA_DIR": str(data)}, cwd_dotenv=cwd)
    assert cfg.fuelix.base_url == "https://api.fuelix.ai"


def test_base_url_from_same_layer_as_key(tmp_path):
    cwd = write(tmp_path / "cwd.env", "FUELIX_API_KEY=k\nFUELIX_BASE_URL=https://fx.test/\n")
    cfg = load_app_config(env={"PAPERBOOKAI_DATA_DIR": str(tmp_path / "d")}, cwd_dotenv=cwd)
    assert cfg.fuelix.base_url == "https://fx.test"


def test_missing_key_names_all_three_places(tmp_path):
    data = tmp_path / "data"
    with pytest.raises(ConfigError) as e:
        load_app_config(env={"PAPERBOOKAI_DATA_DIR": str(data)}, cwd_dotenv=None)
    assert isinstance(e.value, PaperbookError)
    msg = str(e.value)
    assert "FUELIX_API_KEY" in msg and "export" in msg and str(data / ".env") in msg


def test_log_level_is_case_insensitive(tmp_path):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path), "PAPERBOOKAI_LOG_LEVEL": "debug"}
    assert load_app_config(env=env, cwd_dotenv=None).log_level == "DEBUG"


def test_bad_log_level_is_a_config_error(tmp_path):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path), "PAPERBOOKAI_LOG_LEVEL": "verbose"}
    with pytest.raises(ConfigError, match="PAPERBOOKAI_LOG_LEVEL"):
        load_app_config(env=env, cwd_dotenv=None)


def test_default_base_url(tmp_path):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path)}
    assert load_app_config(env=env, cwd_dotenv=None).fuelix.base_url == "https://api.fuelix.ai"


def test_key_not_in_repr(tmp_path):
    env = {"FUELIX_API_KEY": "secret-123", "PAPERBOOKAI_DATA_DIR": str(tmp_path)}
    assert "secret-123" not in repr(load_app_config(env=env, cwd_dotenv=None))
