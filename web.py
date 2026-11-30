import contextlib
import io
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from audacity_workflow import AudacityError, AudacityPipe, Selection, effect_preview
from main import analyze_audio, generate_suggestion, search_and_prepare

PORT = 8000
PAGE = Path(__file__).with_name("web.html")

# What is being reviewed right now. The server handles one request at a time.
state = {"pipe": None, "temp": None, "selection": None, "suggestions": [], "status": [],
         "active": None, "finish": None}


def close_preview(keep=False):
    if state["finish"]:
        state["pipe"].command("Stop:")
        state["finish"](keep)
        if keep:
            state["status"][state["active"]] = "kept"
    state["finish"] = state["active"] = None


def show(index):
    if state["active"] != index:
        close_preview()
        label, preview, value = state["suggestions"][index]
        state["finish"] = preview(state["pipe"], state["selection"], value)
        state["active"] = index


def end_review():
    try:
        if state["pipe"]:
            close_preview()
    finally:
        if state["pipe"]:
            state["pipe"].__exit__(None, None, None)
        if state["temp"]:
            state["temp"].cleanup()
        state.update(pipe=None, temp=None, suggestions=[], status=[], active=None, finish=None)


def search(query, words, mode):
    import librosa

    end_review()
    token = os.environ.get("FREESOUND_API_KEY", "").strip()
    if not token:
        raise ValueError("Set FREESOUND_API_KEY in the terminal before starting web.py.")
    if not mode and not query:
        raise ValueError("Type a description of the sound you want.")

    state["temp"] = TemporaryDirectory()
    temp = Path(state["temp"].name)
    with AudacityPipe() as pipe:
        selection = Selection.capture(pipe)
        source = selection.export(pipe, temp / "selection.wav")
    audio, sample_rate = librosa.load(source, sr=None, mono=False)
    analysis = analyze_audio(audio, sample_rate)

    idea = generate_suggestion(analysis, mode) if mode else None
    if idea:
        query, words = idea["description"], idea["search_terms"]
        print(f"AI idea: {query}")

    args = SimpleNamespace(mode=mode, token=token, pool=12, limit=3, skip_clap=False, output=None)
    suggestions = search_and_prepare(words or query, query, analysis, args, temp, temp)
    if idea:
        suggestions.append((idea["effect"], effect_preview, idea["effect"]))

    state["pipe"] = AudacityPipe().__enter__()
    if Selection.capture(state["pipe"]) != selection:
        raise AudacityError("The Audacity selection changed. Search again.")
    state.update(selection=selection, suggestions=suggestions, status=["open"] * len(suggestions))


def act(path, data):
    index = data.get("index")
    if path == "/search":
        search(data.get("query", "").strip(), data.get("search", "").strip(), data.get("mode") or None)
    elif path == "/play":
        show(index)
        state["pipe"].command("Stop:")
        state["pipe"].command("Play:")
    elif path == "/keep":
        show(index)
        close_preview(keep=True)
    elif path == "/discard":
        if state["active"] == index:
            close_preview()
        state["status"][index] = "discarded"
    elif path == "/stop":
        state["pipe"].command("Stop:")
    elif path == "/done":
        end_review()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        log = io.StringIO()
        result = {}
        try:
            with contextlib.redirect_stdout(log):
                act(self.path, data)
        except Exception as exc:  # show every problem on the page
            result["error"] = str(exc) or type(exc).__name__
        result["log"] = log.getvalue()
        result["items"] = [
            {"label": label, "status": "active" if index == state["active"] else state["status"][index]}
            for index, (label, preview, value) in enumerate(state["suggestions"])
        ]
        self.reply(json.dumps(result).encode("utf-8"), "application/json")

    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # keep the terminal quiet


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"COCONUT is running at http://127.0.0.1:{PORT}  (press Ctrl+C to stop)")
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        end_review()
