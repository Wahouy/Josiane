import json
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from studio import ThreadingHTTPServer, Studio, ORIGIN, endpoint_name


class LocalAssistant(unittest.TestCase):
    def test_repo(self):
        first = endpoint_name("https://github.com/Atelier/Film.git")
        self.assertEqual(first, endpoint_name("https://github.com/atelier/film/"))
        self.assertNotEqual(first, endpoint_name("https://github.com/atelier/film2"))
        with self.assertRaises(ValueError):
            endpoint_name("https://example.com/atelier/film")

    def test_loopback(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Studio) as httpd:
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()
            base = f"http://127.0.0.1:{httpd.server_port}"
            headers = {"Host": ORIGIN.split("//")[1], "Content-Type": "application/json"}
            try:
                with urlopen(Request(base + "/", headers=headers)) as result:
                    html = result.read().decode()
                    self.assertIn("Améliorer mon idée", html)
                    self.assertIn("Générer un scénario complet", html)
                    login = html.split('<form id="login">')[1].split('</form>')[0]
                    self.assertEqual(login.count("<input "), 2)
                for route in ["/studio.js", "/studio.css"]:
                    with urlopen(Request(base + route, headers=headers)) as result:
                        self.assertGreater(len(result.read()), 500)
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base + "/job", b"{}", headers))
                self.assertEqual(error.exception.code, 403)
                headers["Origin"] = ORIGIN
                with urlopen(Request(base + "/job", b'{"key":"","input":{}}', headers)) as result:
                    self.assertIn("error", json.load(result))
            finally:
                httpd.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
