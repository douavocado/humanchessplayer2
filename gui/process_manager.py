"""Subprocess lifecycle management and Xephyr status helpers for the GUI."""
from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from gui.config import REPO_ROOT, normalize_display


@dataclass
class LogEvent:
    kind: str  # "stdout" | "system" | "error" | "exit"
    text: str
    task_name: str = ""
    returncode: Optional[int] = None


def xephyr_pid_file(display: str) -> Path:
    tag = normalize_display(display).lstrip(":")
    return Path(f"/tmp/hcp-xephyr-{tag}.pids")


def is_xephyr_running(display: str) -> bool:
    """Return True if the Xephyr PID recorded for `display` is alive."""
    pid_file = xephyr_pid_file(display)
    if not pid_file.is_file():
        return False
    try:
        first_line = pid_file.read_text(encoding="utf-8").splitlines()[0].strip()
        pid = int(first_line)
    except Exception:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class ManagedProcess:
    """Runs a single managed child process with non-blocking line streaming."""

    def __init__(self, event_queue: "queue.Queue[LogEvent]") -> None:
        self._queue = event_queue
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._task_name: str = ""
        self._stopping: bool = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def task_name(self) -> str:
        with self._lock:
            return self._task_name if (self._proc is not None and self._proc.poll() is None) else ""

    def start(
        self,
        cmd: List[str],
        task_name: str,
        env_overrides: Optional[Dict[str, str]] = None,
        cwd: Path = REPO_ROOT,
        stdin_pipe: bool = False,
    ) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError(f"Another task is already running: {self._task_name}")

            env = os.environ.copy()
            if env_overrides:
                env.update(env_overrides)

            kwargs = dict(
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            if stdin_pipe:
                kwargs["stdin"] = subprocess.PIPE
            if os.name == "posix":
                kwargs["start_new_session"] = True
            else:
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

            self._proc = subprocess.Popen(cmd, **kwargs)
            self._task_name = task_name
            self._stopping = False
            proc = self._proc

        reader = threading.Thread(
            target=self._reader_loop,
            args=(proc, task_name),
            name=f"hcp-reader-{task_name}",
            daemon=True,
        )
        reader.start()

    def _reader_loop(self, proc: subprocess.Popen, task_name: str) -> None:
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                if line:
                    self._queue.put(LogEvent(kind="stdout", text=line, task_name=task_name))
        except Exception as exc:
            self._queue.put(LogEvent(kind="error", text=f"[GUI] Log reader error: {exc}\n", task_name=task_name))
        finally:
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._task_name = ""
                    self._stopping = False
            self._queue.put(
                LogEvent(
                    kind="exit",
                    text=f"[GUI] {task_name} exited with code {rc}.\n",
                    task_name=task_name,
                    returncode=rc,
                )
            )

    def send_line(self, line: str) -> bool:
        """Write a single newline-terminated message to the child's stdin pipe."""
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return False
            try:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
                return True
            except Exception:
                return False

    def stop(self, graceful_timeout: float = 5.0) -> bool:
        """Stop the running process cleanly (SIGINT -> SIGTERM -> SIGKILL).

        Runs the escalation in a background thread so the Tkinter UI stays responsive.
        Returns True if a running process was signalled.
        """
        with self._lock:
            proc = self._proc
            task_name = self._task_name
            if proc is None or proc.poll() is not None:
                return False
            if self._stopping:
                return True
            self._stopping = True

        self._queue.put(
            LogEvent(kind="system", text=f"[GUI] Sending Ctrl+C (SIGINT) to {task_name}...\n", task_name=task_name)
        )

        def _escalate() -> None:
            try:
                self._signal_group(proc, signal.SIGINT)
            except OSError:
                return

            deadline = time.monotonic() + graceful_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return
                time.sleep(0.1)

            if proc.poll() is None:
                self._queue.put(
                    LogEvent(
                        kind="system",
                        text=f"[GUI] {task_name} did not exit after SIGINT; sending SIGTERM...\n",
                        task_name=task_name,
                    )
                )
                try:
                    self._signal_group(proc, signal.SIGTERM)
                except OSError:
                    return

            deadline2 = time.monotonic() + 2.5
            while time.monotonic() < deadline2:
                if proc.poll() is not None:
                    return
                time.sleep(0.1)

            if proc.poll() is None:
                self._queue.put(
                    LogEvent(
                        kind="error",
                        text=f"[GUI] {task_name} still running; force-killing (SIGKILL).\n",
                        task_name=task_name,
                    )
                )
                try:
                    self._signal_group(proc, signal.SIGKILL)
                except OSError:
                    pass

        threading.Thread(target=_escalate, name="hcp-stopper", daemon=True).start()
        return True

    @staticmethod
    def _signal_group(proc: subprocess.Popen, sig: int) -> None:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, sig)
        else:
            if sig == signal.SIGINT and hasattr(signal, "CTRL_BREAK_EVENT"):
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()


def run_oneshot_command(
    cmd: List[str],
    task_name: str,
    event_queue: "queue.Queue[LogEvent]",
    cwd: Path = REPO_ROOT,
    on_done=None,
) -> None:
    """Run a short-lived command (e.g. xephyr_session.sh start/stop/status) in a thread."""

    def _worker() -> None:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                if line:
                    event_queue.put(LogEvent(kind="stdout", text=line, task_name=task_name))
            rc = proc.wait()
            event_queue.put(
                LogEvent(
                    kind="system" if rc == 0 else "error",
                    text=f"[GUI] {task_name} finished (exit {rc}).\n",
                    task_name=task_name,
                    returncode=rc,
                )
            )
        except Exception as exc:
            event_queue.put(LogEvent(kind="error", text=f"[GUI] Failed to run {task_name}: {exc}\n"))
        finally:
            if on_done is not None:
                on_done()

    threading.Thread(target=_worker, name=f"hcp-oneshot-{task_name}", daemon=True).start()
