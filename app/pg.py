"""Minimal PostgreSQL client on the stdlib only: MD5 auth + simple query protocol.

Keeps the image inside the allowed dependency list (no psycopg). The feature-db
Deployment is configured with POSTGRES_HOST_AUTH_METHOD=md5 to match.
"""

import hashlib
import socket
import struct


class PGError(Exception):
    pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise PGError("connection closed by server")
        buf.extend(chunk)
    return bytes(buf)


def _read_msg(sock: socket.socket) -> tuple[bytes, bytes]:
    msg_type = _recv_exact(sock, 1)
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return msg_type, _recv_exact(sock, length - 4)


def _error_text(body: bytes) -> str:
    fields = {}
    i = 0
    while i < len(body) and body[i] != 0:
        code = chr(body[i])
        end = body.index(b"\x00", i + 1)
        fields[code] = body[i + 1:end].decode("utf-8", "replace")
        i = end + 1
    return fields.get("M", "unknown error")


def query(host: str, port: int, user: str, password: str, dbname: str, sql: str, timeout: float = 5.0) -> list[list]:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        params = b"user\x00" + user.encode() + b"\x00database\x00" + dbname.encode() + b"\x00\x00"
        body = struct.pack("!I", 196608) + params
        sock.sendall(struct.pack("!I", len(body) + 4) + body)

        while True:
            msg_type, body = _read_msg(sock)
            if msg_type == b"R":
                (code,) = struct.unpack("!I", body[:4])
                if code == 0:
                    continue
                if code == 5:
                    salt = body[4:8]
                    inner = hashlib.md5((password + user).encode()).hexdigest()
                    token = "md5" + hashlib.md5(inner.encode() + salt).hexdigest()
                    payload = token.encode() + b"\x00"
                    sock.sendall(b"p" + struct.pack("!I", len(payload) + 4) + payload)
                else:
                    raise PGError(f"unsupported authentication method: {code}")
            elif msg_type == b"E":
                raise PGError(_error_text(body))
            elif msg_type == b"Z":
                break

        payload = sql.encode() + b"\x00"
        sock.sendall(b"Q" + struct.pack("!I", len(payload) + 4) + payload)

        rows = []
        while True:
            msg_type, body = _read_msg(sock)
            if msg_type == b"D":
                (ncols,) = struct.unpack("!H", body[:2])
                off, row = 2, []
                for _ in range(ncols):
                    (size,) = struct.unpack("!i", body[off:off + 4])
                    off += 4
                    if size == -1:
                        row.append(None)
                    else:
                        row.append(body[off:off + size].decode("utf-8", "replace"))
                        off += size
                rows.append(row)
            elif msg_type == b"E":
                raise PGError(_error_text(body))
            elif msg_type == b"Z":
                break
        return rows
