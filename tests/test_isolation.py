import json
import socket

import pytest

from gesturecontrol.vision import isolated_client, isolated_worker, isolation


def refuse(code):
    def connect(*args):
        error = OSError("refused")
        error.winerror = code
        raise error
    return connect


@pytest.mark.parametrize("code,blocked", [(10013, True), (10060, False), (12007, False)])
def test_only_an_access_denied_counts_as_blocked(monkeypatch, code, blocked):
    monkeypatch.setattr(socket, "create_connection", refuse(code))
    assert isolated_worker.network_blocked() is blocked


def test_worker_processes_nothing_when_network_is_open(monkeypatch, capsys):
    monkeypatch.setattr(isolated_worker, "network_blocked", lambda: False)
    assert isolated_worker.main() == 2
    assert "nothing was processed" in capsys.readouterr().out


@pytest.mark.parametrize("first", [{"error": "network is not blocked"}, {"ready": True}])
def test_client_rejects_replies_without_proof_of_isolation(monkeypatch, first):
    def launch(arguments, stdin, stdout, stderr):
        import os
        os.write(stdout, (json.dumps(first) + "\n" + json.dumps({"hands": []}) + "\n").encode())
        return 0, 0

    monkeypatch.setattr(isolation, "launch", launch)
    monkeypatch.setattr(isolation, "wait", lambda *args: 0)
    with pytest.raises(isolation.IsolationError):
        isolated_client.detect_isolated([(b"x", {})])
