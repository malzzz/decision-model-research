"""On the Mac, after all API responses have returned, stop only this directory's workers."""

from pathlib import Path
import os
import signal
import subprocess
import time

for i in range(4):
    file = Path(f"server-{i}.pid")
    if not file.exists():
        continue
    pid = int(file.read_text().strip())
    command = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True
    ).stdout
    if not command:
        continue
    expected = [
        str(Path.home() / "macpro-llama/v1.1.1-tosh/build/bin/llama-server"),
        "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        f"--port {19330 + i} ",
        "--alias stock-qwen4 ",
    ]
    if not all(item in command for item in expected):
        raise RuntimeError(f"unexpected command for worker {i}")
    os.kill(pid, signal.SIGTERM)
    print("Stopped research worker", i)
time.sleep(5)
