import pytest

from sandbox import SandboxConfig, SandboxExecutor, load_config


@pytest.fixture
def sandbox():
    with SandboxExecutor(SandboxConfig(max_execution_time_seconds=2)) as sb:
        yield sb


def test_captures_stdout(sandbox):
    result = sandbox.run("print('hello')")
    assert result.ok and result.stdout == "hello\n"


def test_variables_persist_between_runs(sandbox):
    sandbox.run("x = 41")
    assert sandbox.run("print(x + 1)").stdout == "42\n"


def test_exception_is_reported_with_user_frames_only(sandbox):
    result = sandbox.run("1 / 0")
    assert not result.ok
    assert "ZeroDivisionError" in result.error
    assert "worker.py" not in result.error
    assert sandbox.run("print('still alive')").stdout == "still alive\n"


def test_syntax_error_is_reported(sandbox):
    result = sandbox.run("def (")
    assert "SyntaxError" in result.error


def test_timeout_keeps_partial_output_and_recovers(sandbox):
    result = sandbox.run("print('before')\nwhile True:\n    pass")
    assert result.timed_out
    assert result.stdout == "before\n"
    assert "PARTIAL" in result.to_observation()
    # The worker was killed, so a new one starts and state is gone.
    follow_up = sandbox.run("print('next')")
    assert follow_up.ok and follow_up.stdout == "next\n"
    assert follow_up.worker_restarted is False  # we closed it ourselves
    assert sandbox.run("print('x' in dir())").stdout == "False\n"


def test_system_exit_propagates(sandbox):
    with pytest.raises(SystemExit) as info:
        sandbox.run("raise SystemExit(3)")
    assert info.value.code == 3


def test_keyboard_interrupt_propagates(sandbox):
    with pytest.raises(KeyboardInterrupt):
        sandbox.run("raise KeyboardInterrupt")


def test_worker_crash_is_reported(sandbox):
    result = sandbox.run("import os; os._exit(7)")
    assert "terminated unexpectedly" in result.error and "7" in result.error
    assert sandbox.run("print(1)").stdout == "1\n"


def test_worker_does_not_inherit_secrets(sandbox, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "super-secret")
    sandbox.close()  # force a fresh worker with the patched environment
    out = sandbox.run("import os; print(os.environ.get('OPENROUTER_API_KEY'))")
    assert out.stdout == "None\n"


def test_load_config_overrides_and_defaults(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"max_memory_mb": 64}')
    cfg = load_config(path)
    assert cfg.max_memory_mb == 64
    assert cfg.max_execution_time_seconds == 30
    assert "math" in cfg.authorized_imports


def test_invalid_config_rejected(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"max_memory_mb": "lots"}')
    with pytest.raises(ValueError):
        load_config(path)
