import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from sight_reader import llm

OPTIONS = {"body_part": ["Wrist", "Head"], "diagnosis": ["Fracture", "Laceration"]}
NOTE = "36 YOF FELL OFF CURB. DX: LT WRIST FX"


def answer(**kw):
    base = {"body_part_quote": "WRIST FX", "body_part": "Wrist",
            "diagnosis_quote": "dx: lt wrist fx", "diagnosis": "Fracture"}
    return json.dumps({**base, **kw})


@pytest.mark.parametrize("quote, found", [
    ("LT WRIST FX", True), ("lt wrist, fx", True), ("WRIST FRACTURE", False), ("", False),
    ("RIST F", False), ("FX WRIST", False),
])
def test_quotes_must_be_in_the_note(quote, found):
    assert llm.quote_in_note(quote, NOTE) is found


def test_good_answer():
    r = llm.parse_reading(answer(), NOTE, OPTIONS)
    assert (r.body_part, r.diagnosis, r.quotes_found) == ("Wrist", "Fracture", True)


def test_invented_quote_is_caught():
    assert not llm.parse_reading(answer(diagnosis_quote="x-ray shows break"), NOTE, OPTIONS).quotes_found


@pytest.mark.parametrize("text", ["not json", "[1, 2]", "null", '{"body_part": "Wri'])
def test_broken_answers_become_no_answer(text):
    r = llm.parse_reading(text, NOTE, OPTIONS)
    assert r.body_part is None and not r.quotes_found


def test_code_outside_the_list_is_refused():
    assert llm.parse_reading(answer(body_part="Forearm"), NOTE, OPTIONS).body_part is None


def test_prompt_keeps_examples_apart_from_the_note():
    ex = pd.DataFrame({"note": ["10 YOM WRIST FX"], "body_part": ["Wrist"], "diagnosis": ["Fracture"]})
    text = llm.build_prompt(NOTE, OPTIONS, ex)
    assert text.index("10 YOM") < text.index("NOTE TO CODE") < text.index("36 YOF")
    assert "Similar notes" not in llm.build_prompt(NOTE, OPTIONS, None)


def test_client_against_a_stand_in_server():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = json.dumps({"choices": [{"message": {"content": answer()}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        r = llm.ChatReader(f"http://127.0.0.1:{server.server_port}").read(NOTE, OPTIONS)
    finally:
        server.shutdown()
    assert r.body_part == "Wrist" and seen["path"] == "/v1/chat/completions"
    schema = seen["body"]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["body_part"]["enum"] == OPTIONS["body_part"]
