import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Tuple

from audacity_workflow import AudacityError, AudacityPipe, Selection, audition, sample_preview, effect_preview, EFFECTS

CLAP_MODEL = "laion/clap-htsat-unfused"
BEAT_SAMPLE_RATE = 22050   # beat tracker always works at this rate, whatever the file's rate
CLAP_BATCH_SIZE = 4        # small batches keep CPU memory use down
CLAP_MAX_SECONDS = 10      # CLAP only listens to the first 10 seconds of each candidate

@dataclass(frozen=True)
class AudioAnalysis:
    duration: float
    bpm: Optional[float]
    beat_times: Tuple[float, ...]

@dataclass(frozen=True)
class Candidate:
    path: Path
    name: str
    url: str = ""
    author: str = ""
    license: str = ""


# ---------------------------------------------------------------------------
# Step 1: analyze the audio we want to match (tempo and beats)
# ---------------------------------------------------------------------------

def refine_bpm(bpm, beats):
    """Average the beat gaps that agree with the tempo, to cancel frame rounding error."""
    import numpy as np

    intervals = np.diff(beats)
    period = 60 / bpm
    consistent = intervals[np.abs(intervals - period) < 0.2 * period]
    if len(consistent) >= 3:
        return float(60 / np.mean(consistent))
    return bpm


def analyze_audio(audio, sample_rate):
    import librosa
    import numpy as np

    mono = librosa.to_mono(audio)
    if not mono.size or not np.isfinite(mono).all():
        raise ValueError("Audio is empty or contains invalid samples.")

    mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=BEAT_SAMPLE_RATE)
    tempo, frames = librosa.beat.beat_track(y=mono, sr=BEAT_SAMPLE_RATE)
    bpm = float(np.asarray(tempo).item())
    beats = librosa.frames_to_time(frames, sr=BEAT_SAMPLE_RATE)

    if len(beats) < 2 or not math.isfinite(bpm) or bpm <= 0:
        bpm = None  # not enough beats to trust the tempo
    elif len(beats) >= 4:
        bpm = refine_bpm(bpm, beats)

    return AudioAnalysis(
        duration=audio.shape[-1] / sample_rate,
        bpm=bpm,
        beat_times=tuple(float(beat) for beat in beats),
    )


# ---------------------------------------------------------------------------
# Step 2: collect candidate samples (from Freesound or local files)
# ---------------------------------------------------------------------------

def search_freesound(query, token, limit):
    """Return the raw Freesound search results (1 to 30 second sounds)."""
    import requests

    base = {
        "query": query,
        "fields": "id,name,url,username,license,previews,duration",
        "page_size": limit,
    }
    # Freesound has changed its search endpoint over time; on a 400 Bad Request
    # fall back to the older endpoint and, last resort, drop the duration filter.
    attempts = [
        ("https://freesound.org/apiv2/search/", {**base, "filter": "duration:[1 TO 30]"}),
        ("https://freesound.org/apiv2/search/text/", {**base, "filter": "duration:[1 TO 30]"}),
        ("https://freesound.org/apiv2/search/", base),
    ]
    detail = ""
    for url, params in attempts:
        try:
            response = requests.get(
                url,
                headers={"Authorization": f"Token {token}"},
                params=params,
                timeout=20,
            )
        except requests.RequestException as exc:
            raise ValueError(f"Freesound search failed: {exc}") from exc
        if response.status_code in (401, 403):
            raise ValueError("Freesound rejected FREESOUND_API_KEY.")
        if response.status_code == 400:
            detail = response.text.strip()[:300]
            continue
        try:
            response.raise_for_status()
            results = response.json()["results"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise ValueError(f"Freesound search failed: {exc}") from exc
        if "filter" not in params:
            # Filter was dropped, so enforce the 1-30 s range locally when possible.
            results = [r for r in results if 1 <= r.get("duration", 1) <= 30]
        return results
    raise ValueError(f"Freesound search failed (400 Bad Request): {detail}")


def freesound_candidates(query, token, directory, limit):
    """Search Freesound and download each result's preview MP3 into `directory`."""
    import requests

    candidates = []
    for result in search_freesound(query, token, limit):
        previews = result.get("previews") or {}
        preview_url = previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3")
        if not preview_url:
            continue
        try:
            response = requests.get(preview_url, timeout=20)
            response.raise_for_status()
        except requests.RequestException:
            print(f"Skipping unavailable Freesound preview {result['id']}.")
            continue

        path = directory / f"freesound-{int(result['id'])}.mp3"
        path.write_bytes(response.content)
        candidates.append(Candidate(
            path, result["name"], result.get("url", ""),
            result.get("username", ""), result.get("license", ""),
        ))
    return candidates


class NoUsableCandidates(ValueError):
    pass


def load_usable_candidates(candidates):
    """Load each candidate's audio, skipping files that are broken, empty or silent."""
    import librosa
    import numpy as np
    import soundfile as sf

    loaded = []
    for candidate in candidates:
        try:
            audio, rate = librosa.load(candidate.path, sr=None, mono=False)
            if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
                raise ValueError("empty, silent, or invalid audio")
            if audio.ndim == 2 and audio.shape[0] > 2:
                audio = librosa.to_mono(audio)  # more than stereo: fold down to mono
        except (sf.LibsndfileError, OSError, ValueError) as exc:
            print(f"Skipping {candidate.name}: {exc}")
            continue
        loaded.append((candidate, audio, rate))

    if not loaded:
        raise NoUsableCandidates("No usable candidates. Try a different search or local sample files.")
    return loaded


# ---------------------------------------------------------------------------
# Step 3: rank candidates by how well they match the text description
# ---------------------------------------------------------------------------

def clap_scores(description, audio_files):
    """Score each (audio, sample_rate) pair against the description. Higher is a better match."""
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    processor = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).eval()
    rate = processor.feature_extractor.sampling_rate
    text_inputs = processor.tokenizer(
        description, truncation=True, max_length=77, return_tensors="pt",
    )

    scores = []
    for start in range(0, len(audio_files), CLAP_BATCH_SIZE):
        batch = audio_files[start:start + CLAP_BATCH_SIZE]
        clips = [
            librosa.resample(
                librosa.to_mono(audio)[..., :sample_rate * CLAP_MAX_SECONDS],
                orig_sr=sample_rate, target_sr=rate,
            )
            for audio, sample_rate in batch
        ]
        audio_inputs = processor.feature_extractor(
            clips, sampling_rate=rate, return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**audio_inputs, **text_inputs).logits_per_text[0]
        scores.extend(logits.tolist())
    return scores


# ---------------------------------------------------------------------------
# Step 4: adjust a candidate so it fits the target (tempo and length)
# ---------------------------------------------------------------------------

def beat_offset(beats, period):
    import numpy as np

    angles = np.mod(beats, period) / period * 2 * np.pi
    return np.angle(np.mean(np.exp(1j * angles))) / (2 * np.pi) * period  # average position within one beat


def align_to_beat(audio, sample_rate, beats, bpm, target):
    import numpy as np

    period = 60 / max(target.bpm, bpm or 0)  # faster pulse, in case one tempo was read at half speed
    shift = (beat_offset(target.beat_times, period) - beat_offset(beats, period)) % period  # move later by this
    if shift > period / 2:
        shift -= period  # moving earlier is shorter
    count = round(abs(shift) * sample_rate)
    if shift >= 0:
        silence = np.zeros(audio.shape[:-1] + (count,), dtype=audio.dtype)
        return np.concatenate([silence, audio], axis=-1)
    audio = audio[..., count:].copy()
    fade = min(64, audio.shape[-1])
    audio[..., :fade] *= np.linspace(0, 1, fade)  # short fade-in to avoid a click
    return audio


def prepare_sample(audio, sample_rate, target):
    """Tempo-match a clip when a plausible beat rate was detected and fit the selection."""
    import librosa
    import numpy as np

    analysis = analyze_audio(audio, sample_rate)

    # Stretch to the target tempo, if both tempos are known.
    rate = None
    if target.bpm and analysis.bpm:
        # Beat tracking can report the pulse at half or double the musical tempo,
        # so pick whichever reading is closest to the target.
        tempos = (analysis.bpm / 2, analysis.bpm, analysis.bpm * 2)
        closest = min(tempos, key=lambda bpm: abs(math.log(target.bpm / bpm)))
        rate = target.bpm / closest
        if abs(rate - 1) > 0.005:  # ignore tiny differences
            audio = librosa.effects.time_stretch(audio, rate=rate)

    # Move the clip so its beats land on the beats of the selection.
    if target.bpm and target.beat_times:
        beats = analyze_audio(audio, sample_rate)
        nearby = [beat for beat in beats.beat_times if beat < target.duration]
        if nearby:
            audio = align_to_beat(audio, sample_rate, nearby, beats.bpm, target)

    # Trim to the selection's length, with a 10 ms fade-out to avoid a click.
    count = max(1, round(target.duration * sample_rate))
    if audio.shape[-1] > count:
        audio = audio[..., :count].copy()
        fade = min(count, max(1, round(sample_rate * 0.01)))
        audio[..., -fade:] *= np.linspace(1, 0, fade)

    # Time stretching can create peaks beyond the WAV range, so scale them back.
    peak = float(np.max(np.abs(audio)))
    if peak > 1:
        audio = audio / peak

    return audio, analysis.bpm, rate


def prepare_candidates(candidates, description, target, output, limit, use_clap):
    """Rank candidates, prepare the best ones, write them as WAVs, and return the suggestions."""
    import soundfile as sf

    loaded = load_usable_candidates(candidates)

    if use_clap:
        print(f"Ranking {len(loaded)} samples with CLAP...", flush=True)
        scores = clap_scores(description, [(audio, rate) for _, audio, rate in loaded])
        ranked = sorted(zip(scores, loaded), key=lambda item: item[0], reverse=True)
    else:
        ranked = [(None, item) for item in loaded]  # keep the original order

    suggestions = []
    for number, (score, (candidate, audio, sample_rate)) in enumerate(ranked[:limit], 1):
        prepared, bpm, speed = prepare_sample(audio, sample_rate, target)

        output_path = output / f"suggestion-{number:02d}.wav"
        with output_path.open("xb") as wav:
            sf.write(wav, prepared.T, sample_rate, format="WAV", subtype="PCM_24")

        details = f"CLAP {score:.2f}, " if score is not None else ""
        details += f"{bpm:.1f} BPM, speed {speed:.3f}x" if speed is not None else "original speed"
        print(f"{number}. {candidate.name} ({details})")
        if candidate.url:
            print(f"   {candidate.author} | {candidate.url} | {candidate.license}")

        # Details for the web page: why this sample, and who made it.
        info = {
            "kind": "sample",
            "clap": round(score, 2) if score is not None else None,
            "bpm": round(bpm, 1) if bpm else None,
            "speed": round(speed, 3) if speed is not None else None,
            "author": candidate.author,
            "url": candidate.url,
            "license": candidate.license,
        }
        suggestions.append((candidate.name, sample_preview, output_path, info))
    return suggestions


def loop_length(analysis, beats_per_bar=4):
    """Longest whole number of bars (or beats) that fits in the selection.

    Repeating a loop of exactly N bars keeps every copy on the beat grid; repeating
    the raw selection length would drift out of time. Assumes 4/4 by default.
    Returns (seconds, description).
    """
    if not analysis.bpm:
        return analysis.duration, "whole selection (no tempo detected)"
    beat = 60 / analysis.bpm
    bars = int(analysis.duration / (beat * beats_per_bar) + 1e-6)
    if bars:
        return bars * beats_per_bar * beat, f"{bars} bar{'s' if bars > 1 else ''}"
    beats = max(1, int(analysis.duration / beat + 1e-6))
    return beats * beat, f"{beats} beat{'s' if beats > 1 else ''}"

OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

CREATIVITY_MODES = {
    "conventional": (
        "Use a common backing sound such as shaker, tambourine, or soft hand percussion. "
        "Favor a steady subdivision and familiar timbre. Avoid found sounds and novelty effects."
    ),
    "experimental": (
        "Use an unusual but rhythmically usable sound such as tapped glass, brushed paper, "
        "or metallic ticks. Favor an unexpected texture or syncopation that still fits the pulse."
    ),
}


def generate_suggestion(analysis, mode):
    """Generate a sample brief and a fade using audio timing metadata."""
    import requests

    fields = {
        "description": {"type": "string"},
        "search_terms": {"type": "string"},
        "effect": {"type": "string", "enum": list(EFFECTS)},
        "effect_reason": {"type": "string"},
    }
    instructions = (
        "You are COCONUT, a music production assistant. " + CREATIVITY_MODES[mode]
        + " You only receive timing metadata. Do not assume a genre, harmony or instruments. "
          "Suggest one short isolated sample as a musical layer. Describe the proposed sound itself "
          "in one sentence for CLAP. Provide one Freesound search phrase of two to four words "
          "with no commas, alternatives, BPM numbers, or extra keywords. If BPM is missing, "
          "use a texture without a strict beat. The fade applies to the user's original "
          "Audacity selection. Explain the fade in one short sentence."
    )
    context = {
        "duration_seconds": round(analysis.duration, 2),
        "bpm": analysis.bpm,
        "beat_times_seconds": [round(beat, 3) for beat in analysis.beat_times[:32]],
    }
    schema = {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }
    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0.7, "num_predict": 300},
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": json.dumps(context)},
                ],
            },
            timeout=(5, 180),
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        if response.status_code == 404:
            raise ValueError(f"Ollama model unavailable. Run ollama pull {OLLAMA_MODEL}.") from exc
        raise ValueError(f"Ollama request failed (HTTP {response.status_code}).") from exc
    except requests.Timeout as exc:
        raise ValueError("Ollama took too long to generate a suggestion. Try again.") from exc
    except requests.RequestException as exc:
        raise ValueError("Could not reach local Ollama. Start Ollama and try again.") from exc

    try:
        result = response.json()
        if result.get("done") is not True or result.get("done_reason") == "length":
            raise ValueError
        idea = json.loads(result["message"]["content"])
        if not isinstance(idea, dict) or set(idea) != set(fields):
            raise ValueError
        if any(not isinstance(value, str) or not value.strip() for value in idea.values()):
            raise ValueError
        idea = {field: value.strip() for field, value in idea.items()}
        if idea["effect"] not in EFFECTS:
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Ollama did not return a usable music suggestion. Try again.") from exc
    return idea


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Analyze a file instead of the Audacity selection.")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--query", help="Manual sound description for CLAP and Freesound.")
    prompt.add_argument("--mode", choices=CREATIVITY_MODES, help="Generate an AI suggestion.")
    parser.add_argument("--suggest-only", action="store_true",
                        help="Print the AI idea without searching or previewing.")
    parser.add_argument("--search", help="Optional shorter Freesound search terms.")
    parser.add_argument("--local", type=Path, action="append", default=[],
                        help="Use local candidates. Repeat for each file.")
    parser.add_argument("--output", type=Path, help="Save WAVs here instead of previewing in Audacity.")
    parser.add_argument("--pool", type=int, choices=range(1, 31), default=12, metavar="1-30")
    parser.add_argument("--limit", type=int, choices=range(1, 11), default=3, metavar="1-10")
    parser.add_argument("--skip-clap", action="store_true",
                        help="Use search or input order to test the audio workflow without CLAP.")
    args = parser.parse_args()

    matching = args.query is not None or args.mode is not None
    if args.suggest_only and (not args.mode or args.local or args.search or args.output):
        parser.error("--suggest-only requires --mode and cannot be used with --local, --search or --output")
    if (args.local or args.output) and not matching:
        parser.error("--local and --output require --query or --mode")
    if args.search and args.query is None:
        parser.error("--search requires --query. AI modes generate search terms.")
    if matching and args.input and not args.output and not args.suggest_only:
        parser.error("add --output when matching against a file, or omit --input to preview against the Audacity selection")
    if args.query is not None and not args.query.strip():
        parser.error("--query must contain a description")

    args.token = os.environ.get("FREESOUND_API_KEY", "").strip()
    if matching and not args.suggest_only and not args.local and not args.token:
        parser.error("set FREESOUND_API_KEY in your environment or supply local files with --local")
    return parser, args


def search_and_prepare(query, description, analysis, args, temp, output):
    # Broadening is for AI-generated keywords. Manual searches keep the supplied query.
    queries = [query]
    if args.mode:
        words = query.replace(",", " ").split()
        queries.extend(" ".join(words[:count]) for count in range(len(words) - 1, 0, -1))

    for terms in dict.fromkeys(queries):
        print(f"Searching Freesound for: {terms}", flush=True)
        candidates = freesound_candidates(terms, args.token, temp, args.pool)
        try:
            return prepare_candidates(
                candidates, description, analysis, output, args.limit, not args.skip_clap,
            )
        except NoUsableCandidates:
            if not args.mode:
                raise

    if args.output:
        raise NoUsableCandidates("No playable Freesound samples found after broadening the search.")
    return []


def main():
    parser, args = parse_args()

    try:
        import librosa

        with TemporaryDirectory() as directory:
            temp = Path(directory)

            # Get the audio to match: a file, or the selection exported from Audacity.
            if args.input:
                source = args.input
            else:
                with AudacityPipe() as pipe:
                    selection = Selection.capture(pipe)
                    source = selection.export(pipe, temp / "selection.wav")

            audio, sample_rate = librosa.load(source, sr=None, mono=False)
            analysis = analyze_audio(audio, sample_rate)
            print(json.dumps(asdict(analysis), indent=2))

            description, search_terms = args.query, args.search
            idea = None
            if args.mode:
                idea = generate_suggestion(analysis, args.mode)
                description, search_terms = idea["description"], idea["search_terms"]
                print(json.dumps(idea, indent=2))
            if not description or args.suggest_only:
                return

            output = args.output or temp
            output.mkdir(parents=True, exist_ok=True)
            if args.local:
                candidates = [Candidate(path, path.stem) for path in args.local]
                suggestions = prepare_candidates(
                    candidates, description, analysis, output, args.limit, not args.skip_clap,
                )
            else:
                suggestions = search_and_prepare(
                    search_terms or description, description, analysis, args, temp, output,
                )
                if not suggestions:
                    print("No playable Freesound samples found. Previewing the suggested fade only.")

            # Without --output, preview the suggestions inside Audacity.
            if not args.output:
                if idea:
                    effect = idea["effect"]
                    suggestions.append((effect, effect_preview, effect,
                                        {"kind": "effect", "reason": idea["effect_reason"]}))
                    print(f"{len(suggestions)}. {effect} (suggested fade)")
                with AudacityPipe() as pipe:
                    if Selection.capture(pipe) != selection:
                        raise AudacityError("The Audacity selection changed. Rerun on the intended section.")
                    audition(pipe, selection, suggestions)

    except (AudacityError, ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, "\nCancelled.\n")

if __name__ == "__main__":
    main()