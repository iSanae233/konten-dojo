import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from backend import __main__ as launcher


class StartupTests(unittest.TestCase):
    def test_busy_port(self):
        health = dict(version=launcher.APP_VERSION, model_tag=launcher.MODEL_TAG,
                      model_display_name=launcher.MODEL_DISPLAY_NAME,
                      userscript_version=None, update_status={})

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200 if self.path == "/api/health" else 404)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with HTTPServer((launcher.HOST, 0), Handler) as httpd:
            port = httpd.server_port
            with (patch.object(launcher, "PORT", port), patch.object(launcher, "_serve") as serve,
                  patch.object(launcher.webbrowser, "open") as browser):
                for body, auto_open, error in (
                    (json.dumps(health).encode(), True, None),
                    (json.dumps(health).encode(), False, None),
                    (json.dumps(dict(health, version="old")).encode(), True, "版本"),
                    (json.dumps(dict(health, model_tag="other")).encode(), True, "模型"),
                    (b'{"version":"other"}', True, "占用"),
                    (b"<html>", True, "占用"),
                    (json.dumps(health).encode() + b" " * 65536, True, "占用"),
                ):
                    with self.subTest(body=body, auto_open=auto_open), patch.object(
                            launcher.sys, "argv", ["dojo", "--open"] if auto_open else ["dojo"]):
                        browser.reset_mock()
                        httpd.timeout = 2
                        thread = threading.Thread(target=httpd.handle_request)
                        thread.start()
                        if error:
                            with self.assertRaisesRegex(SystemExit, error):
                                launcher.main()
                        else:
                            launcher.main()
                        thread.join()
                        if auto_open and not error:
                            browser.assert_called_once_with(f"http://127.0.0.1:{port}")
                        else:
                            browser.assert_not_called()
                serve.assert_not_called()

    def test_concurrent_startup(self):
        health = dict(version=launcher.APP_VERSION, model_tag=launcher.MODEL_TAG,
                      model_display_name=launcher.MODEL_DISPLAY_NAME)
        with (patch.object(launcher, "_read_health", side_effect=[ConnectionRefusedError, TimeoutError, health]),
              patch.object(launcher.sys, "argv", ["dojo", "--open"]),
              patch.object(launcher.webbrowser, "open") as browser):
            launcher._reuse_running_server()
            browser.assert_called_once_with(f"http://{launcher.HOST}:{launcher.PORT}")

    def test_slow_response_exceeds_total_deadline(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    for byte in b"HTTP/1.1 200 OK\r\n":
                        self.wfile.write(bytes([byte]))
                        time.sleep(0.1)
                except OSError:
                    pass

        with (HTTPServer((launcher.HOST, 0), Handler) as httpd,
              patch.object(launcher, "PORT", httpd.server_port),
              patch.object(launcher, "STARTUP_TIMEOUT", 0.4)):
            httpd.timeout = 2
            thread = threading.Thread(target=httpd.handle_request)
            thread.start()
            started = time.monotonic()
            with self.assertRaisesRegex(SystemExit, "占用"):
                launcher.main()
            self.assertLess(time.monotonic() - started, 1.3)
            thread.join()

    def test_unresponsive_listener(self):
        with (socket.socket() as sock, patch.object(launcher.webbrowser, "open") as browser,
              patch.object(launcher.sys, "argv", ["dojo", "--open"])):
            sock.bind((launcher.HOST, 0))
            sock.listen()
            with patch.object(launcher, "PORT", sock.getsockname()[1]):
                with self.assertRaisesRegex(SystemExit, "占用"):
                    launcher.main()
            browser.assert_not_called()
