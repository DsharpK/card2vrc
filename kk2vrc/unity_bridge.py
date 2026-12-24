"""Talk to a running Unity editor through the mcp-unity package's WebSocket (ws://localhost:8090/McpUnity).

Only used for development and for the optional "import into my open project and take a picture"
check. The tool itself builds packages in its own batch-mode project and never needs this.
A small WebSocket client is written out here so nothing has to be installed.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import sys
import uuid


class UnityBridge:
    def __init__(self, host: str = "localhost", port: int = 8090, timeout: float = 120.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (f"GET /McpUnity HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                   f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
                   "X-Client-Name: kk2vrc\r\n\r\n")
        self.sock.sendall(request.encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("Unity closed the connection during the handshake")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError("Unity refused the WebSocket: " + head.split(b"\r\n", 1)[0].decode(errors="replace"))
        self._buffer = head.split(b"\r\n\r\n", 1)[1]

    def close(self):
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _send_frame(self, opcode: int, payload: bytes):
        mask = os.urandom(4)
        n = len(payload)
        header = bytes([0x80 | opcode])
        if n < 126:
            header += bytes([0x80 | n])
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            header += bytes([0x80 | 127]) + struct.pack(">Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(header + mask + masked)

    def _read(self, n: int) -> bytes:
        while len(self._buffer) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("Unity closed the connection")
            self._buffer += chunk
        out, self._buffer = self._buffer[:n], self._buffer[n:]
        return out

    def _recv_message(self) -> str:
        parts = []
        while True:
            b0, b1 = self._read(2)
            opcode = b0 & 0x0F
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                raise ConnectionError("Unity closed the connection")
            parts.append(payload)
            if b0 & 0x80:
                return b"".join(parts).decode("utf-8", "replace")

    def call(self, method: str, **params):
        request_id = uuid.uuid4().hex
        self._send_frame(0x1, json.dumps({"id": request_id, "method": method, "params": params}).encode())
        while True:
            reply = json.loads(self._recv_message())
            if reply.get("id") in (request_id, None):
                if "error" in reply:
                    raise RuntimeError(f"Unity {method}: {reply['error']}")
                return reply.get("result")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    method = sys.argv[1]
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    with UnityBridge() as unity:
        print(json.dumps(unity.call(method, **params), ensure_ascii=False, indent=1)[:20000])
