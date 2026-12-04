"""Docker container lifecycle manager for SWE-bench evaluation tasks.

Ensures isolated containers are pulled, started cleanly, and reliably removed
on normal exit, exceptions, or ``SIGTERM``/``SIGINT`` process termination.
"""

from __future__ import annotations

import atexit
import re
import signal
import subprocess
import uuid
from types import FrameType
from typing import Any, Callable, Optional


class DockerContainerManager:
    """Manages a single detached SWE-bench Docker container with signal-safe cleanup."""

    def __init__(self, docker_image: str, instance_id: str) -> None:
        self.docker_image = docker_image
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "-", instance_id)[:40]
        self.container_name = f"agent-smith-{safe_id}-{uuid.uuid4().hex[:8]}"
        self._started = False
        self._prev_sigterm: Any = None
        self._prev_sigint: Any = None

    def _ensure_image(self) -> None:
        """Pull ``self.docker_image`` only if it is not already cached locally."""
        inspect = subprocess.run(
            ["docker", "image", "inspect", self.docker_image],
            capture_output=True,
            text=True,
        )
        if inspect.returncode == 0:
            return
        pull = subprocess.run(
            ["docker", "pull", self.docker_image],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if pull.returncode != 0:
            raise RuntimeError(
                f"Failed to pull Docker image '{self.docker_image}': {pull.stderr.strip()}"
            )

    def _install_signal_handlers(self) -> None:
        """Register cleanup hooks so ``SIGTERM``/``SIGINT`` still remove the container."""
        atexit.register(self.cleanup)

        def _handle_signal(signum: int, frame: Optional[FrameType]) -> None:
            self.cleanup()
            prev = self._prev_sigterm if signum == signal.SIGTERM else self._prev_sigint
            if callable(prev):
                prev(signum, frame)
            raise SystemExit(128 + signum)

        try:
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _handle_signal)
            signal.signal(signal.SIGINT, _handle_signal)
        except ValueError:
            # signal.signal only works on the main thread; atexit still covers cleanup
            pass

    def start(self) -> str:
        """Start the detached Docker container and return its container name."""
        if self._started:
            return self.container_name
        self._ensure_image()
        self._install_signal_handlers()

        run_proc = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self.container_name,
                self.docker_image,
                "tail",
                "-f",
                "/dev/null",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if run_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to start container '{self.container_name}': {run_proc.stderr.strip()}"
            )
        self._started = True
        return self.container_name

    def cleanup(self) -> None:
        """Force-stop and remove the container if it was started (idempotent)."""
        if not self._started:
            return
        self._started = False
        subprocess.run(
            ["docker", "rm", "-f", self.container_name],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def __enter__(self) -> "DockerContainerManager":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.cleanup()
