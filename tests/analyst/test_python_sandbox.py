
import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from opspilot.analyst.python_sandbox import PythonSandbox


def make_process(stdout, stderr="", returncode=0):
    process = MagicMock()
    process.stdin = MagicMock()
    process.stdout = MagicMock()
    process.stderr = MagicMock()
    process.returncode = returncode

    process.stdout.read.side_effect = [stdout.encode(), b""]
    process.stderr.read.side_effect = [stderr.encode(), b""]

    return process


def test_rejects_empty_code():
    sandbox = PythonSandbox()

    with pytest.raises(ValueError, match="Python code cannot be empty"):
        sandbox.execute(" ", {})


def test_rejects_non_dictionary_data():
    sandbox = PythonSandbox()

    with pytest.raises(ValueError, match="Input data must be a dictionary"):
        sandbox.execute("result = 1", [])


def test_rejects_non_json_serializable_data():
    sandbox = PythonSandbox()

    with pytest.raises(ValueError, match="JSON serializable"):
        sandbox.execute("result = 1", {"value": object()})


def test_rejects_input_exceeding_limit():
    sandbox = PythonSandbox()

    with pytest.raises(ValueError, match="5 MB limit"):
        sandbox.execute("result = 1", {"value": "x" * (5 * 1024 * 1024)})


@patch("opspilot.analyst.python_sandbox.subprocess.Popen")
def test_executes_code_in_docker(mock_popen):
    response = json.dumps({
        "success": True,
        "result": 42,
    })

    mock_popen.return_value = make_process(response)

    sandbox = PythonSandbox()

    result = sandbox.execute(
        "result = 42",
        {"values": [1, 2, 3]},
    )

    assert result == {
        "success": True,
        "result": 42,
    }

    command = mock_popen.call_args.args[0]

    assert "--network" in command
    assert "none" in command
    assert "--read-only" in command
    assert "--memory" in command
    assert "--cpus" in command
    assert "--cap-drop" in command

    payload = json.loads(
        mock_popen.return_value.stdin.write.call_args.args[0].decode()
    )

    assert payload["code"] == "result = 42"
    assert payload["data"] == {"values": [1, 2, 3]}


@patch("opspilot.analyst.python_sandbox.PythonSandbox._cleanup")
@patch("opspilot.analyst.python_sandbox.subprocess.Popen")
def test_cleans_up_container_after_timeout(mock_popen, mock_cleanup):
    process = make_process("")
    process.wait.side_effect = subprocess.TimeoutExpired(
        cmd="docker run",
        timeout=30,
    )
    process.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="docker run", timeout=30),
        0,
    ]

    mock_popen.return_value = process

    sandbox = PythonSandbox(timeout=30)

    result = sandbox.execute("result = 1", {})

    assert result["success"] is False
    assert "timed out" in result["error"]

    process.kill.assert_called_once()
    mock_cleanup.assert_called_once()


@patch("opspilot.analyst.python_sandbox.subprocess.Popen")
def test_handles_invalid_json_response(mock_popen):
    mock_popen.return_value = make_process("not-json")

    sandbox = PythonSandbox()

    result = sandbox.execute("result = 1", {})

    assert result == {
        "success": False,
        "error": "Sandbox returned invalid JSON",
    }


@patch("opspilot.analyst.python_sandbox.PythonSandbox._cleanup")
@patch("opspilot.analyst.python_sandbox.subprocess.Popen")
def test_rejects_stdout_exceeding_limit(mock_popen, mock_cleanup):
    sandbox = PythonSandbox()

    process = make_process(
        "x" * (sandbox.MAX_STDOUT_BYTES + 1)
    )
    mock_popen.return_value = process

    result = sandbox.execute("result = 1", {})

    assert result["success"] is False
    assert "output exceeded" in result["error"].lower()
    mock_cleanup.assert_called_once()
