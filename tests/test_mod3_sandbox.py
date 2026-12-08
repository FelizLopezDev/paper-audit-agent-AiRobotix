"""Unit tests for Module 3: Isolated Scientific Reproduction Sandbox."""

from pathlib import Path
import pytest

from src.sandbox import run_verification_script


def test_env_isolation_hides_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")
    monkeypatch.setenv("EXTRA_HOST_TOKEN", "should-not-leak")

    script = (
        "import os\n"
        "print('GEMINI_API_KEY=', repr(os.environ.get('GEMINI_API_KEY')))\n"
        "print('EXTRA_HOST_TOKEN=', repr(os.environ.get('EXTRA_HOST_TOKEN')))\n"
    )
    res = run_verification_script(script, data_dir=None)

    assert res["success"] is True
    assert res["timed_out"] is False
    assert "GEMINI_API_KEY= None" in res["stdout"]
    assert "EXTRA_HOST_TOKEN= None" in res["stdout"]
    assert "super-secret-gemini-key" not in res["stdout"]
    assert "super-secret-gemini-key" not in res["stderr"]


def test_network_access_blocked() -> None:
    socket_script = (
        "import socket\n"
        "s = socket.socket()\n"
        "s.connect(('8.8.8.8', 53))\n"
    )
    res_socket = run_verification_script(socket_script, data_dir=None)
    assert res_socket["success"] is False
    assert res_socket["timed_out"] is False
    assert "Network disabled in sandbox" in res_socket["stderr"]

    urllib_script = (
        "import urllib.request\n"
        "urllib.request.urlopen('http://example.com', timeout=2)\n"
    )
    res_urllib = run_verification_script(urllib_script, data_dir=None)
    assert res_urllib["success"] is False
    assert res_urllib["timed_out"] is False
    assert "Network disabled in sandbox" in res_urllib["stderr"]


def test_timeout_enforcement() -> None:
    res = run_verification_script("while True:\n    pass\n", data_dir=None, timeout=2)

    assert res["success"] is False
    assert res["timed_out"] is True


def test_math_reproduction_on_csv(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "sample.csv").write_text(
        "group,value\nA,10.0\nA,12.0\nA,14.0\nB,20.0\nB,22.0\nB,24.0\n",
        encoding="utf-8",
    )

    script = (
        "import pandas as pd\n"
        "from scipy import stats\n"
        "df = pd.read_csv('data/sample.csv')\n"
        "a = df[df['group'] == 'A']['value']\n"
        "b = df[df['group'] == 'B']['value']\n"
        "t_stat, p_val = stats.ttest_ind(a, b)\n"
        "print(f'mean_A={a.mean():.4f}')\n"
        "print(f'mean_B={b.mean():.4f}')\n"
        "print(f't_stat={t_stat:.4f}')\n"
    )
    res = run_verification_script(script, data_dir=data_dir)

    assert res["success"] is True, f"Sandbox stderr: {res['stderr']}"
    assert res["timed_out"] is False
    assert "mean_A=12.0000" in res["stdout"]
    assert "mean_B=22.0000" in res["stdout"]
    assert "t_stat=-6.1237" in res["stdout"]
