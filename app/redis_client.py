"""Minimal Redis client on the stdlib only (RESP2: AUTH, GET, SETNX).

No redis-py, to stay in the allowed dependency list. The feature-db Deployment
runs redis with --requirepass from Secret inference-db (key 'password').
"""

import socket


class RedisError(Exception):
    pass


def _read_line(sock: socket.socket) -> bytes:
    buf = bytearray()
    while not buf.endswith(b"\r\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise RedisError("connection closed by server")
        buf.extend(chunk)
    return bytes(buf[:-2])


def _read_reply(sock: socket.socket):
    line = _read_line(sock)
    kind, payload = line[:1], line[1:]
    if kind == b"+":
        return payload.decode()
    if kind == b"-":
        raise RedisError(payload.decode())
    if kind == b":":
        return int(payload)
    if kind == b"$":
        size = int(payload)
        if size == -1:
            return None
        data = bytearray()
        while len(data) < size + 2:
            chunk = sock.recv(size + 2 - len(data))
            if not chunk:
                raise RedisError("connection closed by server")
            data.extend(chunk)
        return bytes(data[:size]).decode()
    raise RedisError(f"unexpected reply type: {kind!r}")


def _command(sock: socket.socket, *args: str):
    out = bytearray(f"*{len(args)}\r\n".encode())
    for a in args:
        b = a.encode()
        out.extend(f"${len(b)}\r\n".encode())
        out.extend(b)
        out.extend(b"\r\n")
    sock.sendall(bytes(out))
    return _read_reply(sock)


def connect(host: str, port: int, password: str, timeout: float = 5.0) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        if password:
            _command(sock, "AUTH", password)
        return sock
    except Exception:
        sock.close()
        raise


def get(host: str, port: int, password: str, key: str, timeout: float = 5.0):
    with connect(host, port, password, timeout) as sock:
        return _command(sock, "GET", key)


def setnx(host: str, port: int, password: str, key: str, value: str, timeout: float = 5.0) -> bool:
    with connect(host, port, password, timeout) as sock:
        return bool(_command(sock, "SETNX", key, value))
