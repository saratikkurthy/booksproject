import http.client
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.parse
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import web
from telugu_book.web import INDEX_HTML, WebApp


class LanAccessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = WebApp(Path(self.tmp.name) / "web-data")
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), self.app.handler_class())
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, dict(resp.getheaders()), data

    def as_remote(self):
        self.app._client_ip_override = "192.168.1.50"

    def test_localhost_bypasses_code_and_sees_it(self):
        status, _, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Telugu Book", body)
        status, _, body = self.request("GET", "/api/access")
        payload = json.loads(body)
        self.assertTrue(payload["local"])
        self.assertEqual(payload["code"], self.app.access_code)
        self.assertTrue(payload["urls"])

    def test_remote_requires_code_everywhere(self):
        self.as_remote()
        status, _, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"access code", body.lower())
        for path in ("/api/jobs", "/api/health", "/api/access",
                     "/api/jobs/abcdef123456/events",
                     "/api/jobs/abcdef123456/download/x.pdf"):
            status, _, _ = self.request("GET", path)
            self.assertEqual(status, 401, path)
        status, _, _ = self.request(
            "POST", "/api/jobs", body=b"{}",
            headers={"Content-Type": "application/json"})
        self.assertEqual(status, 401)

    def test_login_wrong_then_correct_code_cookie(self):
        self.as_remote()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        status, _, body = self.request(
            "POST", "/login",
            body=urllib.parse.urlencode({"code": "WRONG-CODE"}), headers=form)
        self.assertEqual(status, 401)
        self.assertIn(b"Wrong access code", body)
        # case/dash-insensitive entry
        typed = self.app.access_code.lower().replace("-", "")
        status, headers, _ = self.request(
            "POST", "/login",
            body=urllib.parse.urlencode({"code": typed}), headers=form)
        self.assertEqual(status, 302)
        cookie = headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        pair = cookie.split(";")[0]
        status, _, body = self.request(
            "GET", "/api/jobs", headers={"Cookie": pair})
        self.assertEqual(status, 200)
        self.assertIn(b"jobs", body)
        # code itself is never shown to a remote device
        status, _, body = self.request(
            "GET", "/api/access", headers={"Cookie": pair})
        self.assertNotIn("code", json.loads(body))

    def test_code_persists_and_regeneration_invalidates_cookie(self):
        code = self.app.access_code
        again = WebApp(Path(self.tmp.name) / "web-data")
        self.assertEqual(again.access_code, code)
        self.as_remote()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        _, headers, _ = self.request(
            "POST", "/login",
            body=urllib.parse.urlencode({"code": code}), headers=form)
        pair = headers["Set-Cookie"].split(";")[0]
        # remote cannot regenerate
        status, _, _ = self.request(
            "POST", "/api/access/regenerate", headers={"Cookie": pair})
        self.assertEqual(status, 403)
        # localhost regenerates; old cookie dies
        self.app._client_ip_override = None
        status, _, body = self.request("POST", "/api/access/regenerate")
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(body)["code"], code)
        self.as_remote()
        status, _, _ = self.request(
            "GET", "/api/jobs", headers={"Cookie": pair})
        self.assertEqual(status, 401)

    def test_csrf_cross_site_post_blocked(self):
        self.as_remote()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        _, headers, _ = self.request(
            "POST", "/login",
            body=urllib.parse.urlencode({"code": self.app.access_code}),
            headers=form)
        pair = headers["Set-Cookie"].split(";")[0]
        status, _, _ = self.request(
            "POST", "/api/jobs", body=b"{}",
            headers={"Cookie": pair, "Content-Type": "application/json",
                     "Origin": "http://evil.example"})
        self.assertEqual(status, 403)

    def test_ui_has_access_card(self):
        self.assertIn("Access from other devices", INDEX_HTML)
        self.assertIn("Regenerate access code", INDEX_HTML)
        self.assertIn("Same Wi-Fi", INDEX_HTML)
        self.assertIn("Family over internet (Tailscale)", INDEX_HTML)
        self.assertIn("Install Tailscale on this computer and each family device",
                      INDEX_HTML)
        self.assertIn("share only this computer in Tailscale admin", INDEX_HTML)
        self.assertIn("Keep the computer awake/plugged in", INDEX_HTML)
        self.assertIn("do not port-forward or use Tailscale Funnel",
                      INDEX_HTML)
        self.assertIn("full job control", INDEX_HTML)
        self.assertIn("TCP 8765", INDEX_HTML)

    def test_tailscale_ip_classification_and_urls(self):
        self.assertFalse(web._is_tailscale_ip("100.63.255.255"))
        self.assertTrue(web._is_tailscale_ip("100.64.0.1"))
        self.assertTrue(web._is_tailscale_ip("100.127.255.254"))
        self.assertFalse(web._is_tailscale_ip("100.128.0.1"))
        self.assertFalse(web._is_tailscale_ip("192.168.1.20"))
        ips = ["192.168.1.20", "100.101.102.103", "100.101.102.103",
               "10.0.0.5", "8.8.8.8", "999.1.1.1"]
        self.assertEqual(web.tailscale_urls(8765, ips),
                         ["http://100.101.102.103:8765"])
        lan = web.lan_urls(8765, ips)
        self.assertIn("http://192.168.1.20:8765", lan)
        self.assertIn("http://10.0.0.5:8765", lan)
        self.assertNotIn("http://100.101.102.103:8765", lan)

    def test_interface_output_parsing_mocked(self):
        macos = """
utun4: flags=8051<UP> mtu 1280
\tinet 100.101.102.103 --> 100.101.102.103 netmask 0xffffffff
en0: flags=8863<UP> mtu 1500
\tinet 192.168.1.20 netmask 0xffffff00 broadcast 192.168.1.255
\tinet6 fe80::1%en0 prefixlen 64
"""
        linux = "2: tailscale0: <POINTOPOINT>\n    inet 100.64.1.2/32 scope global tailscale0\n"
        self.assertEqual(web._parse_interface_ipv4s(macos),
                         {"100.101.102.103", "192.168.1.20"})
        self.assertEqual(web._parse_interface_ipv4s(linux), {"100.64.1.2"})
        completed = subprocess.CompletedProcess(
            ["ifconfig"], 0, stdout=macos, stderr="")
        with mock.patch.object(web.shutil, "which",
                               side_effect=lambda name: "/sbin/" + name), \
                mock.patch.object(web.subprocess, "run",
                                  return_value=completed) as run:
            self.assertEqual(web._interface_ipv4s(),
                             {"100.101.102.103", "192.168.1.20"})
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["timeout"], 2)

    def test_access_payload_separates_urls_and_hides_code_remote(self):
        fake = {"urls": ["http://192.168.1.20:8765"],
                "tailscale_urls": ["http://100.101.102.103:8765"]}
        with mock.patch.object(web, "access_urls", return_value=fake):
            status, _, body = self.request("GET", "/api/access")
            payload = json.loads(body)
            self.assertEqual(status, 200)
            self.assertEqual(payload["urls"], fake["urls"])
            self.assertEqual(payload["tailscale_urls"],
                             fake["tailscale_urls"])
            self.assertEqual(payload["code"], self.app.access_code)
            self.as_remote()
            form = {"Content-Type": "application/x-www-form-urlencoded"}
            _, headers, _ = self.request(
                "POST", "/login",
                body=urllib.parse.urlencode({"code": self.app.access_code}),
                headers=form)
            pair = headers["Set-Cookie"].split(";")[0]
            status, _, body = self.request(
                "GET", "/api/access", headers={"Cookie": pair})
            payload = json.loads(body)
            self.assertEqual(status, 200)
            self.assertEqual(payload["tailscale_urls"],
                             fake["tailscale_urls"])
            self.assertNotIn("code", payload)

    def test_new_code_is_12_chars_and_old_saved_code_still_works(self):
        self.assertRegex(
            self.app.access_code,
            r"^[A-HJ-KM-NP-Z2-9]{4}-[A-HJ-KM-NP-Z2-9]{4}-[A-HJ-KM-NP-Z2-9]{4}$")
        status, _, body = self.request("POST", "/api/access/regenerate")
        self.assertEqual(status, 200)
        self.assertRegex(json.loads(body)["code"],
                         r"^[A-HJ-KM-NP-Z2-9]{4}(-[A-HJ-KM-NP-Z2-9]{4}){2}$")
        # A pre-existing 8-character saved code is not force-rotated.
        old_dir = Path(self.tmp.name) / "old-web-data"
        old_dir.mkdir(parents=True)
        (old_dir / "access-code.json").write_text(
            json.dumps({"code": "ABCD-2345"}), encoding="utf-8")
        self.assertEqual(WebApp(old_dir).access_code, "ABCD-2345")

    def test_login_rate_limit_lockout_and_success_clears(self):
        self.as_remote()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        wrong = urllib.parse.urlencode({"code": "WRONG-CODE-XXXX"})
        right = urllib.parse.urlencode({"code": self.app.access_code})
        # Four failures, then success clears the counter.
        for _ in range(4):
            status, _, _ = self.request("POST", "/login", body=wrong,
                                        headers=form)
            self.assertEqual(status, 401)
        status, _, _ = self.request("POST", "/login", body=right,
                                    headers=form)
        self.assertEqual(status, 302)
        for _ in range(4):
            status, _, _ = self.request("POST", "/login", body=wrong,
                                        headers=form)
            self.assertEqual(status, 401)
        # Fifth consecutive failure locks this IP; even the right code is 429.
        status, headers, body = self.request("POST", "/login", body=wrong,
                                             headers=form)
        self.assertEqual(status, 429)
        self.assertIn(b"Too many wrong access-code attempts", body)
        self.assertIn("Retry-After", headers)
        status, _, _ = self.request("POST", "/login", body=right,
                                    headers=form)
        self.assertEqual(status, 429)
        # A different IP is unaffected; localhost is unaffected.
        self.app._client_ip_override = "100.101.102.103"
        status, _, _ = self.request("POST", "/login", body=right,
                                    headers=form)
        self.assertEqual(status, 302)
        self.app._client_ip_override = None
        for _ in range(6):
            self.request("POST", "/login", body=wrong, headers=form)
        status, _, _ = self.request("POST", "/login", body=right,
                                    headers=form)
        self.assertEqual(status, 302)
        # After the lock expires the original IP can log in again.
        self.app._login_failures["192.168.1.50"]["locked_until"] = (
            time.monotonic() - 1)
        self.as_remote()
        status, _, _ = self.request("POST", "/login", body=right,
                                    headers=form)
        self.assertEqual(status, 302)

    def test_secure_cookie_only_on_forwarded_https(self):
        self.as_remote()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        body = urllib.parse.urlencode({"code": self.app.access_code})
        _, headers, _ = self.request("POST", "/login", body=body,
                                     headers=form)
        self.assertNotIn("Secure", headers["Set-Cookie"])
        _, headers, _ = self.request(
            "POST", "/login", body=body,
            headers={**form, "X-Forwarded-Proto": "https"})
        cookie = headers["Set-Cookie"]
        self.assertIn("; Secure", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)


if __name__ == "__main__":
    unittest.main()
