"""One camera: sends recorded pictures over TCP at the times they were taken.

    python runtime/camera.py PORT CAMERA PICTURES

PICTURES has one line per picture: its time in ms and its path. runtime/live_tcp.py
starts one of these for each camera. include/mfs/net.hpp describes the messages.
Prints how late each picture was sent, in ms.
"""

from __future__ import annotations

import socket
import struct
import sys
import time
from pathlib import Path

HEADER = struct.Struct(">4sIQI")  # highest byte first: "MFS1", camera, microseconds, size


def message(camera: int, captured_ms: float, jpeg: bytes) -> bytes:
    return HEADER.pack(b"MFS1", camera, round(captured_ms * 1000), len(jpeg)) + jpeg


def main() -> None:
    port, camera = int(sys.argv[1]), int(sys.argv[2])
    messages = []
    for line in Path(sys.argv[3]).read_text().splitlines():
        captured, path = line.split(maxsplit=1)
        messages.append(
            (float(captured), message(camera, float(captured), Path(path).read_bytes()))
        )

    with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.sendall(bytes([camera]))
        connection.settimeout(60)  # the other cameras may still be starting
        if not connection.recv(1):
            sys.exit("the receiver closed the connection")
        start = time.perf_counter()
        for captured_ms, data in messages:
            due = start + captured_ms / 1000
            time.sleep(max(0.0, due - time.perf_counter()))
            print(f"{(time.perf_counter() - due) * 1000:.3f}")
            connection.sendall(data)
        connection.sendall(message(camera, 0, b""))  # nothing in it means the end


if __name__ == "__main__":
    main()
