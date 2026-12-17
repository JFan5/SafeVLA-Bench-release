"""Readiness must not mistake a TCP self-connection for the policy server."""
import contextlib
import importlib.util
import socket
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("crc_readiness_tests", ROOT / "scripts/launch_robocasa365_batch.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def test_xiaomi_requires_native_listener_after_loading(tmp_path, monkeypatch):
    log = tmp_path / "server.log"
    log.write_text("Loading model...\n")

    def unexpected(*args, **kwargs):
        raise AssertionError("Must not probe before the native listener is ready")

    monkeypatch.setattr(launcher.socket, "create_connection", unexpected)
    assert not launcher.policy_server_ready({"model": "xiaomi-robotics-1"}, log, 33570)


def test_tcp_self_connection_is_not_ready(tmp_path, monkeypatch):
    log = tmp_path / "server.log"
    log.write_text("Server running on 127.0.0.1:33570...\n")
    connection = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 33570),
                                 getpeername=lambda: ("127.0.0.1", 33570))
    monkeypatch.setattr(launcher.socket, "create_connection", lambda *args, **kwargs: contextlib.nullcontext(connection))
    for model in ("xiaomi-robotics-1", "prts", "gr00t-n1.6"):
        assert not launcher.policy_server_ready({"model": model}, log, 33570)


def test_correct_listener_and_distinct_client_endpoint_pass(tmp_path, monkeypatch):
    log = tmp_path / "server.log"
    log.write_text("Server running on 127.0.0.1:33570...\n")
    connection = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 50001),
                                 getpeername=lambda: ("127.0.0.1", 33570))
    monkeypatch.setattr(launcher.socket, "create_connection", lambda *args, **kwargs: contextlib.nullcontext(connection))
    assert launcher.policy_server_ready({"model": "xiaomi-robotics-1"}, log, 33570)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux TCP self-connect regression")
def test_real_tcp_self_connection_is_rejected(tmp_path, monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.bind(("127.0.0.1", 0))
        endpoint = connection.getsockname()
        connection.settimeout(1)
        connection.connect(endpoint)
        assert connection.getsockname() == connection.getpeername()
        log = tmp_path / "server.log"
        log.write_text(f"Server running on 127.0.0.1:{endpoint[1]}...\n")
        monkeypatch.setattr(launcher.socket, "create_connection", lambda *args, **kwargs: contextlib.nullcontext(connection))
        assert not launcher.policy_server_ready({"model": "xiaomi-robotics-1"}, log, endpoint[1])
