"""Vérifications du chat sans téléchargement et sans RunPod."""
import io
import json
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import chat
import studio


class TestChat(unittest.TestCase):
    def test_roles(self):
        for messages in [[], [{}], [{"role":"system","content":"test"}],
                         [{"role":"user","content":"  "}], [{"role":"user","content":"a"*6001}]]:
            with self.assertRaises(ValueError):
                chat.conversation({"messages":messages})

    def test_clips_older_pairs_without_rewriting(self):
        engine = chat.LocalChat()
        self.addCleanup(engine.release)
        sent = []
        question = {"role":"user", "content":"  À l'aube.\n« Bonjour ! »  "}
        def respond(path, body):
            if path == "/apply-template":
                return io.BytesIO(json.dumps({"prompt":str(len(body["messages"]))}).encode())
            if path == "/tokenize":
                count = 3500 if body["content"] == "4" else 60
                return io.BytesIO(json.dumps({"tokens":[1]*count}).encode())
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["messages"][1:], [question])
            return io.BytesIO(b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n')
        items = [dict(role="user",content="A"),dict(role="assistant",content="B"),question]
        with patch.object(engine, "start"), patch.object(engine, "open", side_effect=respond):
            engine.ask(dict(messages=items), sent.append)
        self.assertEqual(sent[-2:], [{"text":"OK"},{"done":True, "truncated":False,"context":1}])

    def test_chat_routes_without_gpu(self):
        with studio.ThreadingHTTPServer(("127.0.0.1", 0), studio.Studio) as server:
            origin = "http://127.0.0.1:" + str(server.server_port)
            with patch.object(studio, "ORIGIN", origin), patch.object(chat.chat, "ask") as ask:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    with urlopen(origin + "/chat") as res:
                        self.assertIn(b"Dolphin", res.read())
                    headers = {"Origin":"https://example.org", "Content-Type":"application/json"}
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(Request(origin + "/chat/message", b"{}", headers))
                    self.assertEqual(caught.exception.code, 403)
                    ask.assert_not_called()
                    ask.side_effect = lambda body, emit: emit({"done": True})
                    headers["Origin"] = origin
                    with urlopen(Request(origin + "/chat/message", b"{}", headers)) as res:
                        self.assertEqual(json.load(res), {"done": True})
                finally:
                    server.shutdown()
