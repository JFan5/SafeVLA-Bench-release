"""Client/server wire protocol: openpi's websocket + msgpack-numpy, byte-compatible with
openpi_client so official openpi servers (serve_policy.py) and evalkit.serve are interchangeable.

The server sends a metadata message on connect; afterwards every request is one packed
observation dict and every reply one packed result dict (a str reply is a server error).
"""
from __future__ import annotations

import functools
import time

import msgpack
import numpy as np


# _pack / _unpack follow openpi_client's msgpack_numpy (openpi, Apache-2.0).
def _pack(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack)


class WebsocketClient:
    def __init__(self, port: int, host: str = "127.0.0.1", timeout_s: float = 1200.0, server=None):
        """``server``: the server's Popen, so a crashed server fails the wait at once."""
        import websockets.sync.client
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self._ws = websockets.sync.client.connect(f"ws://{host}:{port}", compression=None, max_size=None)
                break
            except (ConnectionRefusedError, OSError):
                if server is not None and server.poll() is not None:
                    raise RuntimeError(f"policy server exited with code {server.returncode} before serving")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"policy server on port {port} not ready after {timeout_s:.0f}s")
                time.sleep(2)
        self.metadata = unpackb(self._ws.recv())

    def infer(self, request: dict) -> dict:
        self._ws.send(packb(request))
        reply = self._ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"policy server error:\n{reply}")
        return unpackb(reply)

    def close(self) -> None:
        self._ws.close()


def serve_websocket(infer, port: int, metadata: dict) -> None:
    """Serve one model forever; one connection at a time is all a benchmark worker needs."""
    import traceback
    import websockets.sync.server

    def handler(ws):
        ws.send(packb(metadata))
        for message in ws:
            try:
                ws.send(packb(infer(unpackb(message))))
            except Exception:
                ws.send(traceback.format_exc())
                raise

    with websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None) as server:
        server.serve_forever()
