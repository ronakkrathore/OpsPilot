import json
import subprocess
import threading
import uuid


class PythonSandbox:
    """Execute Python analysis code inside a resource-limited Docker container."""

    MAX_INPUT_BYTES = 5 * 1024 * 1024
    MAX_STDOUT_BYTES = 1 * 1024 * 1024
    MAX_STDERR_BYTES = 256 * 1024
    READ_CHUNK_SIZE = 64 * 1024

    def __init__(
        self,
        image: str = "opspilot-python-sandbox:latest",
        timeout: int = 30,
        memory_limit: str = "512m",
        cpu_limit: str = "1",
    ):
        self.image = image
        self.timeout = timeout
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit

    def execute(self, code: str, data: dict) -> dict:
        """Execute Python code with explicitly supplied JSON data."""

        if not isinstance(code, str) or not code.strip():
            raise ValueError("Python code cannot be empty")

        if not isinstance(data, dict):
            raise ValueError("Input data must be a dictionary")

        try:
            payload = json.dumps({
                "code": code,
                "data": data,
            }).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("Input data must be JSON serializable") from exc

        if len(payload) > self.MAX_INPUT_BYTES:
            raise ValueError("Sandbox input exceeds the 5 MB limit")

        container_name = f"opspilot-analysis-{uuid.uuid4().hex[:12]}"

        command = [
            "docker",
            "run",
            "--rm",
            "--interactive",
            "--name", container_name,
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--memory", self.memory_limit,
            "--memory-swap", self.memory_limit,
            "--cpus", self.cpu_limit,
            "--pids-limit", "64",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "10001:10001",
            self.image,
        ]

        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Docker executable was not found") from exc

        stdout_buffer = bytearray()
        stderr_buffer = bytearray()
        output_exceeded = threading.Event()

        def collect_output(stream, buffer, limit):
            """Read output continuously while retaining only the allowed bytes."""
            try:
                while True:
                    chunk = stream.read(self.READ_CHUNK_SIZE)

                    if not chunk:
                        break

                    remaining = limit - len(buffer)

                    if len(chunk) > remaining:
                        if remaining > 0:
                            buffer.extend(chunk[:remaining])

                        output_exceeded.set()

                        try:
                            process.kill()
                        except OSError:
                            pass

                        continue

                    buffer.extend(chunk)

            finally:
                stream.close()

        def send_input():
            """Send the JSON request to the container."""
            try:
                process.stdin.write(payload)
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                process.stdin.close()

        stdout_thread = threading.Thread(
            target=collect_output,
            args=(process.stdout, stdout_buffer, self.MAX_STDOUT_BYTES),
            daemon=True,
        )

        stderr_thread = threading.Thread(
            target=collect_output,
            args=(process.stderr, stderr_buffer, self.MAX_STDERR_BYTES),
            daemon=True,
        )

        input_thread = threading.Thread(
            target=send_input,
            daemon=True,
        )

        stdout_thread.start()
        stderr_thread.start()
        input_thread.start()

        try:
            process.wait(timeout=self.timeout)

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            self._cleanup(container_name)

            return {
                "success": False,
                "error": f"Execution timed out after {self.timeout} seconds",
            }

        finally:
            input_thread.join(timeout=2)
            stdout_thread.join(timeout=2)
            stderr_thread.join(timeout=2)

        if output_exceeded.is_set():
            self._cleanup(container_name)

            return {
                "success": False,
                "error": "Sandbox output exceeded the allowed size limit",
            }

        stdout = stdout_buffer.decode("utf-8", errors="replace")
        stderr = stderr_buffer.decode("utf-8", errors="replace")

        if process.returncode != 0:
            try:
                result = json.loads(stdout)

                if isinstance(result, dict) and "success" in result:
                    return result

            except json.JSONDecodeError:
                pass

            return {
                "success": False,
                "error": stderr.strip() or "Sandbox execution failed",
            }

        try:
            result = json.loads(stdout)
        except json.JSONDecodeError:
            return {
                "success": False,
                "error": "Sandbox returned invalid JSON",
            }

        if not isinstance(result, dict) or "success" not in result:
            return {
                "success": False,
                "error": "Sandbox returned an invalid response structure",
            }

        return result

    @staticmethod
    def _cleanup(container_name: str) -> None:
        """Force-remove a container if execution fails or times out."""

        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
