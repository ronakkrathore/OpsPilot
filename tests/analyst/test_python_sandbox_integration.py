
import pytest
import subprocess
from opspilot.analyst.python_sandbox import PythonSandbox


@pytest.mark.integration
def test_real_pandas_execution():
    sandbox = PythonSandbox()

    result = sandbox.execute(
        """
import pandas as pd

values = pd.Series([10, 20, 30])
result = int(values.sum())
""",
        {},
    )

    assert result == {
        "success": True,
        "result": 60,
    }


@pytest.mark.integration
def test_real_execution_timeout():
    sandbox = PythonSandbox(timeout=3)

    result = sandbox.execute(
        "while True:\n    pass",
        {},
    )

    assert result["success"] is False
    assert "timed out" in result["error"]
    containers = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            "name=opspilot-analysis-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert not containers.stdout.strip()