import contextlib
import io
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from audacity_workflow import (AudacityError, AudacityPipe, Selection, effect_preview,
                               repeat_track, song_end)
from main import analyze_audio, generate_suggestion, loop_length, search_and_prepare

PORT = 8000
PAGE = Path(__file__).with_name("web.html")

# What is being reviewed right now. The server handles one request at a time.
# kept: suggestion index -> name of its kept sample track in Audacity.
# notes: suggestion index -> short message shown under it (e.g. the last repeat).
state = {"pipe": None, "temp": None, "selection": None, "analysis": None, "idea": None,
         "suggestions": [], "status": [], "kept": {}, "notes": {},
         "active": None, "finish": None}


def close_preview(keep=False):
    if state["finish"]:
        state["pipe"].command("Stop:")
        kept_name = state["finish"](keep)
        if keep:
            state["status"][state["active"]] = "kept"
            if kept_name:  # samples return their track name, effects return None
                state["kept"][state["active"]] = kept_name
    state["finish"] = state["active"] = None


def show(index):
    if state["active"] != index:
        close_preview()
        label, preview, value, info = state["suggestions"][index]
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
        state.update(pipe=None, temp=None, selection=None, analysis=None, idea=None,
                     suggestions=[], status=[], kept={}, notes={}, active=None, finish=None)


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
        suggestions.append((idea["effect"], effect_preview, idea["effect"],
                            {"kind": "effect", "reason": idea["effect_reason"]}))

    state["pipe"] = AudacityPipe().__enter__()
    if Selection.capture(state["pipe"]) != selection:
        raise AudacityError("The Audacity selection changed. Search again.")
    state.update(selection=selection, analysis=analysis, suggestions=suggestions,
                 status=["open"] * len(suggestions),
                 idea={"mode": mode, "description": query, "search": words or query,
                       **({"effect": idea["effect"], "reason": idea["effect_reason"]} if idea else {})})


def repeat(index, until, every):
    """Repeat a kept sample on the beat grid from the selection start until `until`."""
    if index not in state["kept"]:
        raise ValueError("Keep this sample first, then repeat it.")
    if every not in (1, 2):
        raise ValueError("Choose every loop or every other loop.")
    close_preview()  # a pending preview would otherwise sit in between

    pipe, selection = state["pipe"], state["selection"]
    loop, loop_text = loop_length(state["analysis"])
    end = song_end(pipe) if until in (None, "") else float(until)
    if end <= selection.start + loop:
        raise ValueError(f"Choose an end after {selection.start + loop:.1f} s "
                         f"(one loop is {loop:.2f} s).")

    pipe.command("Stop:")
    copies = repeat_track(pipe, selection, state["kept"][index], loop, end, every)
    pattern = "every loop" if every == 1 else "every other loop"
    state["notes"][index] = (f"Loop of {loop_text} ({loop:.2f} s) repeated {copies}× "
                             f"({pattern}) until {end:.1f} s.")


def check():
    """Report whether Audacity is reachable and what is selected, without changing anything."""
    try:
        if state["pipe"]:
            selection = Selection.capture(state["pipe"])
        else:
            with AudacityPipe() as pipe:
                selection = Selection.capture(pipe)
    except AudacityError as exc:
        return {"check": {"ok": False, "message": str(exc)}}
    length = selection.end - selection.start
    hint = " Tip: 5–10 seconds works best." if not 3 <= length <= 15 else ""
    return {"check": {"ok": True, "start": round(selection.start, 2), "end": round(selection.end, 2),
                      "message": f"Audacity connected. Selected {length:.1f} s.{hint}"}}


def act(path, data):
    index = data.get("index")
    if path == "/check":
        return check()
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
    elif path == "/repeat":
        repeat(index, data.get("until"), int(data.get("every", 1)))
    elif path == "/stop":
        state["pipe"].command("Stop:")
    elif path == "/done":
        end_review()


def summary():
    """What the page needs to know about the current search."""
    analysis, selection = state["analysis"], state["selection"]
    if not analysis:
        return None
    loop, loop_text = loop_length(analysis)
    return {
        "start": round(selection.start, 2),
        "duration": round(analysis.duration, 2),
        "bpm": round(analysis.bpm, 1) if analysis.bpm else None,
        "loop": f"{loop_text} ({loop:.2f} s)",
        "song_end": round(song_end(state["pipe"]), 1) if state["pipe"] else None,
        "idea": state["idea"],
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        log = io.StringIO()
        result = {}
        try:
            with contextlib.redirect_stdout(log):
                result.update(act(self.path, data) or {})
        except Exception as exc:  # show every problem on the page
            result["error"] = str(exc) or type(exc).__name__
        result["log"] = log.getvalue()
        try:
            result["summary"] = summary()
        except Exception:  # Audacity unreachable: the page still shows the list
            result["summary"] = None
        result["items"] = [
            {"label": label, "info": info, "note": state["notes"].get(index, ""),
             "repeatable": index in state["kept"],
             "status": "active" if index == state["active"] else state["status"][index]}
            for index, (label, preview, value, info) in enumerate(state["suggestions"])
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
