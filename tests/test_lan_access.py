import http.client
import json
import sys
import tempfile
import threading
import unittest
import urllib.parse
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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


if __name__ == "__main__":
    unittest.main()
