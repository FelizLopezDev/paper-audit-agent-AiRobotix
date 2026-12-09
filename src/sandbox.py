"""Isolated scientific reproduction sandbox with environment stripping, network guard, and timeout."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap

from src.data_catalog import build_multi_table_catalog

NETWORK_GUARD = """import socket as _socket

_orig_socket = _socket.socket


def _blocked_network(*args, **kwargs):
    raise RuntimeError("Network disabled in sandbox")


class _BlockedSocket(_orig_socket):
    def __new__(cls, *args, **kwargs):
        raise RuntimeError("Network disabled in sandbox")

    def __init__(self, *args, **kwargs):
        raise RuntimeError("Network disabled in sandbox")


_socket.socket = _BlockedSocket
_socket.create_connection = _blocked_network
_socket.getaddrinfo = _blocked_network
"""


def _coerce_output(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream


def run_verification_script(
    script_code: str, data_dir: Path | None, timeout: int = 30
) -> dict:
    """Execute a verification Python script in an isolated temporary directory without network or secrets."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)
        if data_dir is not None and Path(data_dir).is_dir():
            shutil.copytree(Path(data_dir), tmp_dir / "data", dirs_exist_ok=True)

        clean_script = textwrap.dedent(script_code).lstrip("\n")
        verify_path = tmp_dir / "verify.py"
        verify_path.write_text(
            f"{NETWORK_GUARD}\n{clean_script}\n",
            encoding="utf-8",
        )

        isolated_env = {"PATH": os.environ.get("PATH", "")}
        if sys.platform == "win32" and "SYSTEMROOT" in os.environ:
            isolated_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        try:
            proc = subprocess.run(
                [sys.executable, "verify.py"],
                cwd=tmp_dir,
                env=isolated_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return {
                "success": proc.returncode == 0,
                "stdout": _coerce_output(proc.stdout),
                "stderr": _coerce_output(proc.stderr),
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "success": False,
                "stdout": _coerce_output(exc.stdout),
                "stderr": _coerce_output(exc.stderr),
                "timed_out": True,
            }
