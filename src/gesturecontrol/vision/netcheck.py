"""Observe the sandboxed worker's network connections from outside."""

from __future__ import annotations

import subprocess
import threading


def watch_sockets(pid: int, stop: threading.Event, seen: list) -> None:
    """Every 10 s, ask Windows which network connections the worker owns."""
    while True:
        table = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
        seen.append([line.split() for line in table.splitlines()
                     if line.split()[-1:] == [str(pid)]])
        if stop.wait(10):
            return
