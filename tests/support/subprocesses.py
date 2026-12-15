"""Python subprocesses with their own set of JAX devices."""

from __future__ import annotations

import os
import socket
import subprocess
import sys


def start_python(script: str, *args: str, devices: int = 1) -> subprocess.Popen[str]:
    """Run *script* in a process where JAX sees *devices* CPU devices."""
    environment = os.environ | {
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices}",
    }
    return subprocess.Popen(
        [sys.executable, "-c", script, *args],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def start_hosts(script: str, count: int = 2) -> list[subprocess.Popen[str]]:
    """Run *script* in *count* processes that can form one JAX cluster.

    Each one gets the port of the coordinator and its own index as arguments.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    return [start_python(script, port, str(host)) for host in range(count)]


def assert_succeeds(process: subprocess.Popen[str], *, timeout: float = 300) -> None:
    """Wait for *process*, and show its output if it failed."""
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        raise
    assert process.returncode == 0, output
