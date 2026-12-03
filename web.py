import contextlib
import io
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from audacity_workflow import (
    AudacityError,
    AudacityPipe,
    EFFECT_SPECS,
    Selection,
    default_effect_params,
    effect_preview,
)
from main import (
    CREATIVITY_MODES,
    analyze_audio,
    generate_effect_suggestion,
    generate_suggestion,
    search_and_prepare,
)
PORT = 8000
PAGE = Path(__file__).with_name("web.html")

# What is being reviewed right now. The server handles one request at a time.
state = {
    "pipe": None, "temp": None, "selection": None, "suggestions": [], "status": [],
    "active": None, "finish": None, "reply": "", "idea": None, "analysis": None,
}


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
        state.update(
            pipe=None, temp=None, suggestions=[], status=[],
            active=None, finish=None, reply="", idea=None, analysis=None,
        )

def search(query, mode, kind, provider="openai", song_context=""):
    import librosa

    end_review()
    if kind not in ("loop", "one-shot", "effect"):
        raise ValueError("Choose Loop, One-Shot, or Effect before running.")
    if mode not in CREATIVITY_MODES:
        raise ValueError("Choose either Conventional or Experimental creativity mode.")
    if not query:
        raise ValueError("Please enter a prompt describing your wish.")

    token = os.environ.get("FREESOUND_API_KEY", "").strip()
    if kind != "effect" and not token:
        raise ValueError("Set FREESOUND_API_KEY in the terminal before starting web.py.")

    state["temp"] = TemporaryDirectory()
    temp = Path(state["temp"].name)
    capture_kind = "loop" if kind == "effect" else kind
    with AudacityPipe() as pipe:
        selection = Selection.capture(pipe, kind=capture_kind)
        source = selection.export(pipe, temp / "selection.wav")
    audio, sample_rate = librosa.load(source, sr=None, mono=False)
    analysis = analyze_audio(audio, sample_rate)
    state["analysis"] = {
        "duration": round(analysis.duration, 2),
        "bpm": round(analysis.bpm, 1) if analysis.bpm else None,
        "brightness": analysis.brightness,
        "energy": analysis.energy,
    }
    print(f"Librosa analysis: {json.dumps(state['analysis'])}")

    if kind == "effect":
        idea = generate_effect_suggestion(
            analysis, mode, user_prompt=query, song_context=song_context, provider=provider
        )
        state["idea"] = idea
        state["reply"] = idea["reply"]
        effect_name = idea["effect"]
        print(f"AI effect: {idea['effect']} — {idea['reason']}")
        suggestions = [(
            f"{effect_name}: {idea['reason']}",
            effect_preview,
            {"effect": effect_name, "params": default_effect_params(effect_name)},
        )]
    else:
        idea = generate_suggestion(
            analysis, mode, kind=kind, user_prompt=query, song_context=song_context, provider=provider
        )
        state["idea"] = idea
        state["reply"] = idea["reply"]
        print(f"Freesound query: '{idea['search_terms']}'")
        print(f"CLAP target: '{idea['description']}'")

        a_start, _ = selection.analysis_bounds
        args = SimpleNamespace(
            mode=mode, kind=kind, token=token, pool=20, limit=3,
            skip_clap=False, output=None,
            selection_start=selection.start, analysis_start=a_start,
        )
        suggestions = search_and_prepare(
            idea["search_terms"],
            idea["description"],
            analysis,
            args,
            temp,
            temp,
            selection_start=selection.start,
            analysis_start=a_start,
            kind=kind,
        )

    state["pipe"] = AudacityPipe().__enter__()
    if Selection.capture(state["pipe"], kind=capture_kind) != selection:
        raise AudacityError("The Audacity selection changed. Run again.")
    state.update(selection=selection, suggestions=suggestions, status=["open"] * len(suggestions))

def act(path, data):
    index = data.get("index")
    if path == "/search":
        search(
            data.get("query", "").strip(),
            data.get("mode", "conventional").strip(),
            data.get("kind", "loop").strip(),
            data.get("provider", "openai").strip(),
            data.get("song_context", "").strip(),
        )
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
    elif path == "/tweak":
        label, preview, value = state["suggestions"][index]
        if isinstance(value, dict):
            value["params"] = data.get("params", value.get("params", {}))
            if state["active"] == index:
                close_preview(keep=False)
            show(index)
            state["pipe"].command("Stop:")
            state["pipe"].command("Play:")
    elif path == "/handoff":
        if state["active"] == index:
            close_preview(keep=False)
        else:
            state["selection"].restore(state["pipe"])
        state["status"][index] = "manual"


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
        result["reply"] = state["reply"]
        result["idea"] = state["idea"]
        result["analysis"] = state["analysis"]
        result["log"] = log.getvalue()
        items_payload = []
        for index, (label, preview, value) in enumerate(state["suggestions"]):
            item_info = {
                "label": label,
                "status": "active" if index == state["active"] else state["status"][index],
                "is_effect": isinstance(value, dict),
            }
            if isinstance(value, dict):
                eff = value["effect"]
                item_info["effect_name"] = eff
                item_info["params"] = value.get("params", {})
                item_info["param_schema"] = EFFECT_SPECS[eff]["params"]
            items_payload.append(item_info)
        result["items"] = items_payload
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
