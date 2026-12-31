import errno
import http.client
import json
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from backend.ai.satori_identity import MODEL_DISPLAY_NAME, MODEL_TAG
from backend.ai.satori_config import default_device, torch_available
from backend import APP_VERSION

HOST = "127.0.0.1"
PORT = 8765
STARTUP_TIMEOUT = 5


def _preimport_torch():
    # Python's module lock also gates the regular import in bundle._check_cuda.
    # Leave device probing and the CPU fallback to that single initialization path.
    if not torch_available():
        return
    try:
        import torch  # noqa: F401
    except Exception:
        pass


class _QuietPollFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "/api/puzzle_analysis/" not in record.getMessage()


def _stop_reading(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # The response already closed the socket.


def _read_health(deadline):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=max(0, min(1, deadline - time.monotonic())))
    conn.connect()
    # Socket timeouts alone do not bound a slow stream of headers or body bytes.
    timer = threading.Timer(deadline - time.monotonic(), _stop_reading, args=(conn.sock,))
    timer.start()
    try:
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError
        body = response.read(65537)
        if len(body) > 65536:
            raise ValueError
        data = json.loads(body)
        if not isinstance(data, dict) or not {
            "version", "model_tag", "model_display_name", "userscript_version", "update_status"
        }.issubset(data):
            raise ValueError
        return data
    finally:
        timer.cancel()
        conn.close()


def _reuse_running_server():
    # A simultaneous launch can reserve the socket before Uvicorn accepts requests.
    deadline = time.monotonic() + STARTUP_TIMEOUT
    conflict = f"端口 {PORT} 已被占用，无法确认道场服务。请检查旧窗口或占用端口的程序。"
    while time.monotonic() < deadline:
        try:
            data = _read_health(deadline)
            if time.monotonic() >= deadline:
                raise TimeoutError
            break
        except (TimeoutError, ConnectionError):
            time.sleep(max(0, min(0.1, deadline - time.monotonic())))
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise SystemExit(conflict) from None
    else:
        raise SystemExit(conflict)
    if (data["version"] != APP_VERSION or data["model_tag"] != MODEL_TAG
            or data["model_display_name"] != MODEL_DISPLAY_NAME):
        raise SystemExit(f"端口 {PORT} 上的道场版本或模型不同，请先保存对局并关闭旧窗口。")
    print(f"魂天道场已在运行，复用 http://{HOST}:{PORT}")
    if "--open" in sys.argv:
        webbrowser.open(f"http://{HOST}:{PORT}")


def _open_browser_when_ready(server):
    for _ in range(120):
        if server.started:
            webbrowser.open(f"http://{HOST}:{PORT}")
            return
        time.sleep(0.25)


def main():
    with socket.socket() as sock:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, PORT))
            sock.listen()
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10013:
                return _reuse_running_server()
            raise
        _serve(sock)


def _serve(sock):
    if (os.getenv("DOJO_SKIP_WARMUP") != "1" and default_device() in ("auto", "cuda")
            and torch_available()):
        threading.Thread(target=_preimport_torch, name="torch-import", daemon=True).start()

    from backend.api.server import app
    import uvicorn

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(f"魂天道场 v{APP_VERSION}")
        except Exception:
            pass

    logging.getLogger("uvicorn.access").addFilter(_QuietPollFilter())
    print("=" * 62, flush=True)
    print(f"  魂天道场 v{APP_VERSION}  |  作者：B站UP主 忆灬曾经的过去", flush=True)
    print("  开源地址：https://github.com/iqichen/konten-dojo", flush=True)
    print("=" * 62, flush=True)
    print(f"魂天道场 v{APP_VERSION} · {MODEL_DISPLAY_NAME} · http://{HOST}:{PORT}", flush=True)
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=PORT))
    if "--open" in sys.argv:
        threading.Thread(target=_open_browser_when_ready, args=(server,), daemon=True).start()
    server.run(sockets=[sock])
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
