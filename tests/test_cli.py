from paperbookai.cli import run
from paperbookai.config import AppConfig, FuelixConfig
from paperbookai.core import Paperbook


def test_missing_key_exits_1_with_message(tmp_path, capsys):
    assert run(env={"PAPERBOOKAI_DATA_DIR": str(tmp_path / "pb")}, cwd_dotenv=None) == 1
    assert "FUELIX_API_KEY" in capsys.readouterr().err


def test_with_key_prints_version_and_data_dir(tmp_path, capsys):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path / "pb")}
    seen = []
    assert run(env=env, cwd_dotenv=None, interactive=lambda core, console: seen.append(core)) == 0
    out = capsys.readouterr().out
    assert "0.1.0" in out and str(tmp_path / "pb") in out and len(seen) == 1
    assert (tmp_path / "pb" / "logs" / "app.log").exists()


def test_not_a_terminal_exits_1(tmp_path, capsys):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path / "pb")}
    assert run(env=env, cwd_dotenv=None) == 1  # pytest's stdin/stdout are not terminals
    captured = capsys.readouterr()
    assert "paperbookai needs an interactive terminal." in captured.err
    assert "0.1.0" in captured.out


def test_ctrl_c_escaping_exits_130_without_traceback(tmp_path, capsys):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path / "pb")}

    def boom(core, console):
        raise KeyboardInterrupt

    assert run(env=env, cwd_dotenv=None, interactive=boom) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_data_dir_that_is_a_file_exits_1(tmp_path, capsys):
    f = tmp_path / "file"
    f.write_text("x")
    assert run(env={"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(f)}, cwd_dotenv=None) == 1
    assert str(f) in capsys.readouterr().err


def test_second_instance_exits_1(tmp_path, capsys):
    data = tmp_path / "pb"
    with Paperbook.open(AppConfig(FuelixConfig("k", "https://fx.test"), data, "INFO")):
        assert run(env={"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(data)}, cwd_dotenv=None) == 1
    assert "already running" in capsys.readouterr().err


def run_in(data, capsys):
    code = run(env={"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(data)}, cwd_dotenv=None)
    return code, capsys.readouterr().err


def test_corrupt_database_exits_1_without_traceback(tmp_path, capsys):
    data = tmp_path / "pb"
    data.mkdir()
    (data / "paperbook.db").write_bytes(b"this is not a database" * 100)
    code, err = run_in(data, capsys)
    assert code == 1
    assert str(data / "paperbook.db") in err and "Traceback" not in err
    assert len(err.strip().splitlines()) == 1


def test_unwritable_log_exits_1_without_traceback(tmp_path, capsys):
    log_file = tmp_path / "pb" / "logs" / "app.log"
    log_file.parent.mkdir(parents=True)
    log_file.write_text("")
    log_file.chmod(0o400)
    try:
        code, err = run_in(tmp_path / "pb", capsys)
    finally:
        log_file.chmod(0o600)
    assert code == 1
    assert str(log_file) in err and "Traceback" not in err
    assert len(err.strip().splitlines()) == 1


def test_unexpected_error_exits_1_with_a_plain_message(tmp_path, capsys):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path / "pb")}

    def boom(core, console):
        raise OSError("disk full")

    assert run(env=env, cwd_dotenv=None, interactive=boom) == 1
    err = capsys.readouterr().err
    assert "OSError" in err and "disk full" in err and "Traceback" not in err
