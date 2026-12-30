"""A run that succeeded must not die at exit because a controller thread held stderr.

On 2026-12-30 ``tt-bio predict`` printed ``Done: 1 ok, 0 failed`` and then aborted (exit 134):
``could not acquire lock for <_io.BufferedWriter name='<stderr>'> at interpreter shutdown``.
A request thread was still holding a worker's ``/lease``, found the stopped worker gone when the
hold ran out, and printed ``socketserver``'s traceback while the main thread was finalising.

Stdlib and ``tt_bio.host_controller`` only, so it runs on a bare interpreter.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from tt_bio.host_controller import ControllerServer

REPO = Path(__file__).resolve().parents[1]
PAD = b"x"

CHILD = textwrap.dedent(
    """
    import json, socket, struct, sys, time
    from pathlib import Path
    from tt_bio.host_controller import ControllerServer

    server = ControllerServer(0, Path(sys.argv[1]) / "c.sqlite3")
    server.serve_in_background()
    worker = {"worker_id": "w", "host": "h", "device_id": 0, "accelerator": "cpu", "label": "w"}
    body = json.dumps({"worker": worker, "batch_size": 1, "wait_s": 2.0}).encode()
    conn = socket.create_connection(("127.0.0.1", server.port))
    conn.sendall(b"POST /lease HTTP/1.0\\r\\nContent-Length: %d\\r\\n\\r\\n" % len(body) + body)
    time.sleep(0.5)  # the controller is now holding the lease
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    conn.close()  # the worker is stopped: its socket resets

    began = time.monotonic()
    server.shutdown()
    time.sleep(max(0.0, began + 2.5 - time.monotonic()))  # past the end of the hold
    print("exiting", flush=True)
    sys.exit(7)
    """
)


def _full_pipe() -> tuple[int, int]:
    """A pipe nobody has room to write to, so a thread printing to it keeps stderr's lock."""
    read, write = os.pipe()
    os.set_blocking(write, False)
    try:
        while True:
            os.write(write, PAD * 4096)
    except BlockingIOError:
        pass
    os.set_blocking(write, True)
    return read, write


def test_a_held_lease_does_not_outlive_shutdown_and_abort_the_exit(tmp_path):
    read, write = _full_pipe()
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    child = subprocess.Popen([sys.executable, "-c", CHILD, str(tmp_path)], cwd=REPO, env=env,
                             stdout=subprocess.PIPE, stderr=write)
    os.close(write)
    try:
        marker = child.stdout.readline()
        time.sleep(2.5)  # the child finalises while stderr is still full
        err = b""
        while chunk := os.read(read, 65536):
            err += chunk
        code = child.wait(30)
    finally:
        child.kill()
        os.close(read)
        child.stdout.close()

    err = err.lstrip(PAD).decode(errors="replace")
    assert marker == b"exiting\n", err
    # Both: unfixed, the abort is a race, but the printed traceback is not.
    assert (code, err) == (7, "")


def test_an_idle_connection_does_not_hang_shutdown(tmp_path, capfd):
    server = ControllerServer(0, tmp_path / "c.sqlite3")
    server.serve_in_background()
    with socket.create_connection(("127.0.0.1", server.port)) as idle:
        time.sleep(0.2)  # accepted, and its thread is waiting for a request that never comes
        began = time.monotonic()
        server.shutdown()
        assert time.monotonic() - began < 5
        idle.settimeout(5)
        assert idle.recv(1) == b""
    assert capfd.readouterr().err == ""


def test_only_a_client_that_left_is_silent(tmp_path, capfd):
    server = ControllerServer(0, tmp_path / "c.sqlite3")
    try:
        for exc in (BrokenPipeError("gone"), ValueError("a real bug")):
            try:
                raise exc
            except Exception:
                server.httpd.handle_error(None, ("127.0.0.1", 1))
    finally:
        server.httpd.server_close()
    err = capfd.readouterr().err
    assert "a real bug" in err and "gone" not in err
