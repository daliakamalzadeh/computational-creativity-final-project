import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

# Effects we can preview, mapped to the Audacity command that applies them.
EFFECTS = {"fade-in": "FadeIn:", "fade-out": "FadeOut:"}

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
    tracks: tuple  # indexes of the selected tracks

    @classmethod
    def capture(cls, pipe):
        """Read the current selection from Audacity and check it is usable."""
        bounds = pipe.info("Selection")
        tracks = tuple(
            index for index, track in enumerate(pipe.info("Tracks")) if track["selected"]
        )
        if bounds["End"] <= bounds["Start"] or not tracks:
            raise AudacityError("Highlight a time range on an audio track in Audacity.")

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
            mode = "Add" if position else "Set"  # first track replaces, the rest are added
            pipe.command(f"Select: Track={track} TrackCount=1 Mode={mode}")

    def export(self, pipe, destination):
        """Save the selected audio to a new .wav file."""
        destination = Path(destination).resolve()
        if destination.suffix.lower() != ".wav" or destination.exists():
            raise AudacityError("Choose a new .wav file for the selection export.")

        # Audacity can export to its temp directory even when Windows blocks
        # the Audacity process from writing directly to the project folder.
        with TemporaryDirectory() as directory:
            staged = Path(directory) / "selection.wav"
            pipe.command(f"Export2: Filename={quote(staged)} NumChannels=2")
            if not staged.is_file() or staged.stat().st_size <= 44:  # 44 bytes = empty WAV header
                raise AudacityError("Audacity did not produce a usable selection export.")
            with staged.open("rb") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
        return destination


def sample_preview(pipe, selection, path):
    """Import a sample file and place it at the start of the selection."""
    marker = f"COCONUT-preview-{uuid4().hex}"  # unique name so we can find the new track

    def find_track():
        for index, track in enumerate(pipe.info("Tracks")):
            if track["name"] == marker:
                return index
        raise AudacityError("The preview track could not be found in this project.")

    # Name for a kept track. The short id keeps it unique, so a later repeat
    # finds this track even when earlier searches kept tracks with the same stem.
    kept_name = f"{path.stem} {marker[-4:]}"

    def finish(keep):
        """Keep (rename) or remove the preview track. Returns the kept track's name."""
        track = find_track()
        pipe.command(f"Select: Track={track} TrackCount=1 Mode=Set")
        if keep:
            pipe.command(f"SetTrack: Name={quote(kept_name)}")  # give it a proper name
        else:
            pipe.command("RemoveTracks:")
        selection.restore(pipe)
        return kept_name if keep else None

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
            pipe.command(f"SetClip: At={middle_of_clip} Start={selection.start}")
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


def effect_preview(pipe, selection, effect):
    """Apply an effect to the selection; rejecting it simply undoes it."""
    selection.restore(pipe)
    pipe.command(EFFECTS[effect])

    def finish(keep):
        if not keep:
            pipe.command("Undo:")
        selection.restore(pipe)

    return finish


def repeat_track(pipe, selection, track_name, loop, until, every=1):
    """Repeat the first `loop` seconds of a kept sample track until `until` seconds.

    The sample starts at the selection start. `every=2` leaves one loop of silence
    between repeats. Running it again first trims the track back to a single loop,
    so a new end point or pattern replaces the earlier repeats.
    Returns the number of copies pasted after the original.
    """
    tracks = pipe.info("Tracks")
    matches = [index for index, track in enumerate(tracks) if track["name"] == track_name]
    if not matches:
        raise AudacityError(f"Track '{track_name}' is no longer in the project.")
    index = matches[0]
    start, loop_end = selection.start, selection.start + loop

    def select(begin, end):
        pipe.command(f"SelectTime: Start={begin} End={end} RelativeTo=ProjectStart")
        pipe.command(f"Select: Track={index} TrackCount=1 Mode=Set")

    def track_end():
        return pipe.info("Tracks")[index].get("end", loop_end)

    # 1. Trim everything after the first loop (also earlier repeats).
    if track_end() > loop_end + 1e-3:
        select(loop_end, track_end())
        pipe.command("Delete:")

    # 2. A 10 ms fade at the loop end prevents a click where copies meet.
    select(max(start, loop_end - 0.01), loop_end)
    pipe.command("FadeOut:")

    # 3. Copy one loop and paste it at every loop position up to `until`.
    select(start, loop_end)
    pipe.command("Copy:")
    copies = 0
    position = start + every * loop
    while position < until - 1e-3:
        select(position, position)
        pipe.command("Paste:")
        copies += 1
        position += every * loop

    # 4. Cut off whatever the last copy pasted beyond `until`.
    if copies and track_end() > until + 1e-3:
        select(until, track_end())
        pipe.command("Delete:")

    selection.restore(pipe)
    return copies


def song_end(pipe):
    """End time of the last audio in the project, in seconds."""
    return max((track.get("end", 0) for track in pipe.info("Tracks")), default=0)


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
        label, preview, value = candidates[index][:3]  # a 4th item may hold details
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