from paperbookai.cli import run


def test_missing_key_exits_with_a_message(tmp_path, capsys):
    assert run(env={"PAPERBOOKAI_DATA_DIR": str(tmp_path)}, cwd_dotenv=None) == 1
    assert "FUELIX_API_KEY" in capsys.readouterr().err


def test_startup_prints_version_and_data_folder(tmp_path, capsys):
    env = {"FUELIX_API_KEY": "k", "PAPERBOOKAI_DATA_DIR": str(tmp_path)}
    assert run(env=env, cwd_dotenv=None) == 0
    out = capsys.readouterr().out
    assert "PaperbookAI" in out and str(tmp_path) in out
