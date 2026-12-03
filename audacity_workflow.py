import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

# Parameterized Audacity effect presets: each maps to a command template,
# optional post-commands (e.g. Limiter:), and slider definitions for the web UI.
EFFECT_SPECS = {
    "fade-in": {"cmd": "FadeIn:", "post": [], "params": []},
    "fade-out": {"cmd": "FadeOut:", "post": [], "params": []},
    "reverse": {"cmd": "Reverse:", "post": [], "params": []},
    "invert-phase": {"cmd": "Invert:", "post": [], "params": []},
    "echo": {
        "cmd": "Echo: Delay={Delay} Decay={Decay}",
        "post": [],
        "params": [
            {"key": "Delay", "label": "Delay (s)", "min": 0.05, "max": 2.0, "step": 0.05, "default": 0.3},
            {"key": "Decay", "label": "Decay", "min": 0.05, "max": 0.95, "step": 0.05, "default": 0.4},
        ],
    },
    "slapback-delay": {
        "cmd": "Echo: Delay={Delay} Decay={Decay}",
        "post": [],
        "params": [
            {"key": "Delay", "label": "Delay (s)", "min": 0.03, "max": 0.4, "step": 0.01, "default": 0.11},
            {"key": "Decay", "label": "Decay", "min": 0.05, "max": 0.85, "step": 0.05, "default": 0.35},
        ],
    },
    "reverb": {
        "cmd": "Reverb: RoomSize={RoomSize} WetGain={WetGain}",
        "post": [],
        "params": [
            {"key": "RoomSize", "label": "Room Size (%)", "min": 5, "max": 100, "step": 5, "default": 75},
            {"key": "WetGain", "label": "Wet Gain (dB)", "min": -24, "max": 6, "step": 1, "default": -1},
        ],
    },
    "lowpass-muffled": {
        "cmd": "Low-passFilter: FREQUENCY={FREQUENCY} ROLLOFF=dB24",
        "post": [],
        "params": [
            {"key": "FREQUENCY", "label": "Cutoff (Hz)", "min": 150, "max": 6000, "step": 50, "default": 900},
        ],
    },
    "highpass-thin": {
        "cmd": "High-passFilter: FREQUENCY={FREQUENCY} ROLLOFF=dB24",
        "post": [],
        "params": [
            {"key": "FREQUENCY", "label": "Cutoff (Hz)", "min": 100, "max": 5000, "step": 50, "default": 750},
        ],
    },
    "bass-boost": {
        "cmd": "BassAndTreble: Bass={Bass} Treble={Treble} Gain=-2 Link_Sliders=0",
        "post": [],
        "params": [
            {"key": "Bass", "label": "Bass (dB)", "min": -12, "max": 15, "step": 1, "default": 7},
            {"key": "Treble", "label": "Treble (dB)", "min": -12, "max": 15, "step": 1, "default": -2},
        ],
    },
    "treble-crisp": {
        "cmd": "BassAndTreble: Bass={Bass} Treble={Treble} Gain=-2 Link_Sliders=0",
        "post": [],
        "params": [
            {"key": "Bass", "label": "Bass (dB)", "min": -12, "max": 15, "step": 1, "default": -2},
            {"key": "Treble", "label": "Treble (dB)", "min": -12, "max": 15, "step": 1, "default": 7},
        ],
    },
    "phaser": {
        "cmd": "Phaser: Freq={Freq} DryWet={DryWet}",
        "post": [],
        "params": [
            {"key": "Freq", "label": "LFO Rate (Hz)", "min": 0.1, "max": 4.0, "step": 0.1, "default": 0.5},
            {"key": "DryWet", "label": "Dry/Wet (0-255)", "min": 0, "max": 255, "step": 5, "default": 128},
        ],
    },
    "wahwah": {
        "cmd": "Wahwah: Freq={Freq} Resonance={Resonance}",
        "post": [],
        "params": [
            {"key": "Freq", "label": "LFO Rate (Hz)", "min": 0.2, "max": 5.0, "step": 0.1, "default": 1.5},
            {"key": "Resonance", "label": "Resonance", "min": 0.5, "max": 10.0, "step": 0.5, "default": 2.5},
        ],
    },
    "tremolo": {
        "cmd": "Tremolo: wet={wet} lfo={lfo}",
        "post": [],
        "params": [
            {"key": "wet", "label": "Depth (%)", "min": 10, "max": 100, "step": 5, "default": 70},
            {"key": "lfo", "label": "Speed (Hz)", "min": 0.5, "max": 20.0, "step": 0.5, "default": 4.0},
        ],
    },
    "distortion-overdrive": {"cmd": 'Distortion: Type="Soft Overdrive"', "post": ["Limiter:"], "params": []},
    "distortion-fuzz": {"cmd": 'Distortion: Type="Hard Clipping"', "post": ["Limiter:"], "params": []},
    "compressor": {"cmd": "Compressor:", "post": ["Normalize:"], "params": []},
    "normalize": {"cmd": "Normalize:", "post": [], "params": []},
}

EFFECTS = list(EFFECT_SPECS)

def default_effect_params(effect_name):
    """Return a dict of default parameter values for a given effect."""
    return {p["key"]: p["default"] for p in EFFECT_SPECS[effect_name]["params"]}


def build_effect_commands(effect_name, custom_params=None):
    """Format the Audacity command list using defaults merged with any user-tweaked values."""
    spec = EFFECT_SPECS[effect_name]
    values = default_effect_params(effect_name)
    if custom_params:
        for p in spec["params"]:
            key = p["key"]
            if key in custom_params:
                raw = float(custom_params[key])
                clamped = max(p["min"], min(p["max"], raw))
                values[key] = int(round(clamped)) if isinstance(p["default"], int) else round(clamped, 4)
    main_cmd = spec["cmd"].format(**values) if values else spec["cmd"]
    return [main_cmd, *spec["post"]]
# Accepted answers at the prompt. A number jumps to that suggestion.
ANSWERS = {
    "k": "keep", "keep": "keep",
    "p": "previous", "previous": "previous",
    "q": "quit", "quit": "quit",
}


class AudacityError(RuntimeError):
    pass


class AudacityPipe:
    """Connection to Audacity's scripting pipe (use with a `with` block)."""

    def __enter__(self):
        if sys.platform == "win32":
            to_audacity, from_audacity = r"\\.\pipe\ToSrvPipe", r"\\.\pipe\FromSrvPipe"
            self.ending = b"\r\n\0"
        else:
            prefix = "/tmp/audacity_script_pipe"
            to_audacity = f"{prefix}.to.{os.getuid()}"
            from_audacity = f"{prefix}.from.{os.getuid()}"
            self.ending = b"\n"

        self.writer = self.reader = None
        try:
            self.writer = open(to_audacity, "wb")
            self.reader = open(from_audacity, "rb")
        except OSError as exc:
            self._close()
            raise AudacityError(
                "Open one project in Audacity, enable mod-script-pipe in Preferences "
                "→ Modules, and restart Audacity."
            ) from exc
        return self

    def __exit__(self, *exc_info):
        self._close()

    def _close(self):
        for handle in (self.reader, self.writer):
            if handle:
                handle.close()

    def command(self, command):
        """Send one command and return its output; raise if Audacity reports a failure."""
        self.writer.write(command.encode("utf-8") + self.ending)
        self.writer.flush()

        # The reply ends with a blank line, after at least one line of output.
        lines = []
        while True:
            raw = self.reader.readline()
            if not raw:
                raise AudacityError("Audacity closed the scripting connection.")
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                lines.append(line)
            elif lines:
                break

        if lines[-1] != "BatchCommand finished: OK":
            name = command.split(":", 1)[0]
            raise AudacityError(f"{name} failed: {' '.join(lines)}")
        return "\n".join(lines[:-1])

    def info(self, kind):
        """Ask Audacity for Tracks, Clips or Selection info, parsed from JSON."""
        return json.loads(self.command(f"GetInfo: Type={kind} Format=JSON"))


def quote(value):
    """Wrap a value in quotes for an Audacity command, rejecting unsafe characters."""
    value = str(value)
    if any(character in value for character in '"\r\n\0'):
        raise AudacityError("The filename or track name contains unsupported characters.")
    return f'"{value}"'


@dataclass(frozen=True)
class Selection:
    start: float
    end: float
    tracks: tuple  # indexes of the selected audio tracks

    @property
    def analysis_bounds(self):
        return self.start, self.end

    @classmethod
    def capture(cls, pipe, kind=None):
        """Read the current highlighted selection from Audacity and verify it contains audio."""
        bounds = pipe.info("Selection")
        all_tracks = pipe.info("Tracks")
        tracks = tuple(
            i for i, t in enumerate(all_tracks)
            if t.get("selected") and t.get("kind", "wave") == "wave"
        )
        if bounds["End"] <= bounds["Start"] or not tracks:
            raise AudacityError("Highlight a time range on an audio track in Audacity first.")

        has_audio = any(
            clip["track"] in tracks
            and clip["start"] < bounds["End"]
            and clip["end"] > bounds["Start"]
            for clip in pipe.info("Clips")
        )
        if not has_audio:
            raise AudacityError("The highlighted range does not contain an audio clip.")
        return cls(bounds["Start"], bounds["End"], tracks)

    def restore(self, pipe):
        """Re-select the original time range and tracks."""
        pipe.command(f"SelectTime: Start={self.start} End={self.end} RelativeTo=ProjectStart")
        for position, track in enumerate(self.tracks):
            mode = "Add" if position else "Set"
            pipe.command(f"Select: Track={track} TrackCount=1 Mode={mode}")

    def export(self, pipe, destination):
        """Save the highlighted audio selection to a new .wav file."""
        destination = Path(destination).resolve()
        if destination.suffix.lower() != ".wav" or destination.exists():
            raise AudacityError("Choose a new .wav file for the selection export.")

        with TemporaryDirectory() as directory:
            staged = Path(directory) / "selection.wav"
            pipe.command(f"Export2: Filename={quote(staged)} NumChannels=2")
            if not staged.is_file() or staged.stat().st_size <= 44:
                raise AudacityError("Audacity did not produce a usable selection export.")
            with staged.open("rb") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
        return destination

def sample_preview(pipe, selection, path):
    """Import a sample file and place it at start_time (or selection.start)."""
    if isinstance(path, tuple):
        path, start_time = path
    else:
        start_time = selection.start

    marker = f"COCONUT-preview-{uuid4().hex}"

    def find_track():
        for index, track in enumerate(pipe.info("Tracks")):
            if track["name"] == marker:
                return index
        raise AudacityError("The preview track could not be found in this project.")

    def finish(keep):
        track = find_track()
        pipe.command(f"Select: Track={track} TrackCount=1 Mode=Set")
        if keep:
            pipe.command(f"SetTrack: Name={quote(path.stem)}")  # give it a proper name
        else:
            pipe.command("RemoveTracks:")
        selection.restore(pipe)

    if not path.is_file():
        raise AudacityError(f"Sample file does not exist: {path}")
    quote(path.stem)  # fail early if the name can't be used as a track name

    with TemporaryDirectory() as directory:
        # Import a copy named with the marker, so the new track gets that name.
        staged = Path(directory) / f"{marker}{path.suffix}"
        shutil.copyfile(path, staged)
        tracks_before = len(pipe.info("Tracks"))
        pipe.command(f"Import2: Filename={quote(staged.resolve())}")

        try:
            track = find_track()
            clips = [clip for clip in pipe.info("Clips") if clip["track"] == track]
            if len(pipe.info("Tracks")) != tracks_before + 1 or len(clips) != 1:
                raise AudacityError("Use a sample file containing a single mono or stereo clip.")

            # Move the clip so it starts where the selection starts.
            middle_of_clip = (clips[0]["start"] + clips[0]["end"]) / 2
            pipe.command(f"Select: Track={track} TrackCount=1 Mode=Set")
            pipe.command(f"SetClip: At={middle_of_clip} Start={start_time}")
            selection.restore(pipe)
        except (AudacityError, OSError, ValueError):
            # Setup failed: remove the imported track so the project is left clean.
            try:
                finish(False)
            except AudacityError as cleanup_error:
                raise AudacityError(
                    f"Preview setup failed. Inspect Audacity before continuing: {cleanup_error}"
                ) from cleanup_error
            raise
    return finish

def effect_preview(pipe, selection, value):
    """Apply an Audacity effect (with optional tweaked params); rejecting undoes all steps."""
    if isinstance(value, dict):
        effect_name = value["effect"]
        custom_params = value.get("params")
    else:
        effect_name = value
        custom_params = None

    selection.restore(pipe)
    commands = build_effect_commands(effect_name, custom_params)

    applied = 0
    try:
        for cmd in commands:
            pipe.command(cmd)
            applied += 1
    except Exception:
        for _ in range(applied):
            pipe.command("Undo:")
        selection.restore(pipe)
        raise

    def finish(keep):
        if not keep:
            for _ in range(applied):
                pipe.command("Undo:")
        selection.restore(pipe)

    return finish

def ask_decision(count):
    """Prompt until the user gives a valid answer: a number, previous, keep or quit."""
    while True:
        answer = input(f"[1-{count}] Jump  [P]revious  [K]eep  [Q]uit: ").strip().lower()
        if answer.isdigit() and 1 <= int(answer) <= count:
            return int(answer) - 1
        if answer in ANSWERS:
            return ANSWERS[answer]


def audition(pipe, selection, candidates):
    print("In Audacity, press Space to listen. Stop playback before deciding.")
    print("Leave the project and its edits alone while a preview is pending.")

    index = 0
    while True:
        label, preview, value = candidates[index]
        print(f"Preview {index + 1}: {label}")
        finish = preview(pipe, selection, value)
        decision = "quit"  # if anything interrupts the prompt, undo the preview
        try:
            decision = ask_decision(len(candidates))
        finally:
            finish(decision == "keep")

        if decision == "previous":
            index = max(index - 1, 0)
        elif isinstance(decision, int):
            index = decision
        else:
            print(f"{'Kept' if decision == 'keep' else 'Stopped'}: {label}")
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Save the selected audio to a new WAV.")
    parser.add_argument("--sample", action="append", type=Path, default=[],
                        help="A local sample to preview. Repeat for multiple suggestions.")
    parser.add_argument("--effect", action="append", choices=EFFECTS, default=[],
                        help="An effect to preview. Repeat for multiple suggestions.")
    options = parser.parse_args()

    # Each candidate is (label, function that sets up the preview, its argument).
    candidates = [(path.stem, sample_preview, path) for path in options.sample]
    candidates += [(effect, effect_preview, effect) for effect in options.effect]
    if not options.export and not candidates:
        parser.error("provide --export, --sample, or --effect")

    try:
        with AudacityPipe() as pipe:
            selection = Selection.capture(pipe)
            print(f"Selected {selection.start:.3f} to {selection.end:.3f} seconds.")
            if options.export:
                print(f"Exported {selection.export(pipe, options.export)}")
            if candidates:
                audition(pipe, selection, candidates)
    except (AudacityError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, "\nPreview cancelled.\n")


if __name__ == "__main__":
    main()