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
MIN_STRETCH_RATE = 0.75
MAX_STRETCH_RATE = 1.33
BAR_LENGTH_TOLERANCE = 0.15  # clip must be within 15% of 1, 2, 4, or 8 bars
VALID_BAR_COUNTS = (1, 2, 4, 8)

@dataclass(frozen=True)
class AudioAnalysis:
    duration: float
    bpm: Optional[float]
    beat_times: Tuple[float, ...]
    brightness: str = "balanced"
    energy: str = "moderate"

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
        bpm = None
    else:
        intervals = np.diff(beats)
        med = float(np.median(intervals))
        consistent_ratio = float(np.mean(np.abs(intervals - med) < 0.15 * med)) if med > 0 else 0.0
        if consistent_ratio < 0.70:
            bpm = None  # irregular intervals -> not a steady rhythmic pulse
        elif len(beats) >= 4:
            bpm = refine_bpm(bpm, beats)

    centroid = float(np.mean(librosa.feature.spectral_centroid(y=mono, sr=BEAT_SAMPLE_RATE)))
    brightness = "dark/low-end" if centroid < 1500 else ("bright/high-end" if centroid > 3200 else "mid-range")

    rms = float(np.mean(librosa.feature.rms(y=mono)))
    energy = "quiet/sparse" if rms < 0.03 else ("loud/dense" if rms > 0.12 else "moderate")

    return AudioAnalysis(
        duration=audio.shape[-1] / sample_rate,
        bpm=bpm,
        beat_times=tuple(float(beat) for beat in beats),
        brightness=brightness,
        energy=energy,
    )

# ---------------------------------------------------------------------------
# Step 2: collect candidate samples (from Freesound or local files)
# ---------------------------------------------------------------------------

def search_freesound(query, token, limit, kind="loop", target_duration=4.0):
    """Return the raw Freesound search results (1 to 30 second sounds)."""
    import requests

    if kind == "one-shot":
        dur_filter = "duration:[0.2 TO 4]"
    else:
        min_dur = 2 if target_duration >= 4.0 else 1
        dur_filter = f"duration:[{min_dur} TO 30]"

    try:
        response = requests.get(
            "https://freesound.org/apiv2/search/",
            headers={"Authorization": f"Token {token}"},
            params={
                "query": query,
                "fields": "id,name,url,username,license,previews",
                "filter": dur_filter,
                "page_size": limit,
            },
            timeout=20,
        )
        if response.status_code in (401, 403):
            raise ValueError("Freesound rejected FREESOUND_API_KEY.")
        response.raise_for_status()
        return response.json()["results"]
    except (requests.RequestException, KeyError) as exc:
        raise ValueError(f"Freesound search failed: {exc}") from exc


def freesound_candidates(query, token, directory, limit, kind="loop", target_duration=4.0):
    """Search Freesound and download each result's preview MP3 into `directory`."""
    import requests

    candidates = []
    for result in search_freesound(query, token, limit, kind, target_duration):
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

def prepare_loop(audio, sample_rate, target, start_time):
    """Stretch, bar-quantize (Option C), tile, and beat-align a loop to cover target.duration."""
    import librosa
    import numpy as np

    analysis = analyze_audio(audio, sample_rate)
    if not target.bpm or not analysis.bpm:
        return None  # reject non-rhythmic candidates in Loop mode

    tempos = (analysis.bpm / 2, analysis.bpm, analysis.bpm * 2)
    closest = min(tempos, key=lambda bpm: abs(math.log(target.bpm / bpm)))
    rate = target.bpm / closest
    if rate < MIN_STRETCH_RATE or rate > MAX_STRETCH_RATE:
        return None  # reject candidates outside safe stretch cap

    if abs(rate - 1.0) > 0.005:
        audio = librosa.effects.time_stretch(audio, rate=rate)

    # Trim pre-beat silence so Beat 1 starts at sample 0 before measuring bar length
    stretched = analyze_audio(audio, sample_rate)
    if stretched.beat_times and stretched.beat_times[0] > 0:
        lead = round(stretched.beat_times[0] * sample_rate)
        if lead < audio.shape[-1]:
            audio = audio[..., lead:]

    # Option C: verify clip length is close to 1, 2, 4, or 8 bars at target.bpm
    bar_duration = 4.0 * (60.0 / target.bpm)
    active_duration = audio.shape[-1] / sample_rate
    detected_bars = active_duration / bar_duration
    nearest_bars = min(VALID_BAR_COUNTS, key=lambda b: abs(detected_bars - b))
    if abs(detected_bars - nearest_bars) / nearest_bars > BAR_LENGTH_TOLERANCE:
        return None  # awkward length (e.g. 2.62 bars) -> move to next CLAP candidate

    # Snap single cycle to exact nearest_bars and apply 5 ms seam micro-fades
    cycle_samples = max(1, round(nearest_bars * bar_duration * sample_rate))
    if audio.shape[-1] > cycle_samples:
        audio = audio[..., :cycle_samples].copy()
    elif audio.shape[-1] < cycle_samples:
        pad = np.zeros(audio.shape[:-1] + (cycle_samples - audio.shape[-1],), dtype=audio.dtype)
        audio = np.concatenate([audio, pad], axis=-1)

    seam_fade = min(cycle_samples // 4, max(1, round(sample_rate * 0.005)))
    audio[..., :seam_fade] *= np.linspace(0, 1, seam_fade)
    audio[..., -seam_fade:] *= np.linspace(1, 0, seam_fade)

    # Tile across target.duration (+1 beat slack for alignment), align beats, then crop
    repeats = max(1, math.ceil((target.duration + (60.0 / target.bpm)) / (nearest_bars * bar_duration)))
    tiled = np.tile(audio, repeats)

    if target.beat_times:
        tiled_analysis = analyze_audio(tiled, sample_rate)
        nearby = [b for b in tiled_analysis.beat_times if b < target.duration]
        if nearby:
            tiled = align_to_beat(tiled, sample_rate, nearby, target.bpm, target)

    count = max(1, round(target.duration * sample_rate))
    if tiled.shape[-1] > count:
        tiled = tiled[..., :count].copy()
        fade = min(count, max(1, round(sample_rate * 0.01)))
        tiled[..., -fade:] *= np.linspace(1, 0, fade)

    peak = float(np.max(np.abs(tiled)))
    if peak > 1.0:
        tiled = tiled / peak

    return tiled, analysis.bpm, rate, start_time


def prepare_oneshot(audio, sample_rate, selection_start):
    """Trim leading silence and place a single hit right at the start of the selection."""
    import librosa
    import numpy as np

    trimmed, _ = librosa.effects.trim(audio, top_db=35)
    if trimmed.size:
        audio = trimmed

    # Cap overly long files at 4s with a smooth fade-out and 2 ms attack de-click
    max_samples = round(4.0 * sample_rate)
    if audio.shape[-1] > max_samples:
        audio = audio[..., :max_samples].copy()
        fade_out = round(0.05 * sample_rate)
        audio[..., -fade_out:] *= np.linspace(1, 0, fade_out)

    fade_in = min(audio.shape[-1], max(1, round(0.002 * sample_rate)))
    audio = audio.copy()
    audio[..., :fade_in] *= np.linspace(0, 1, fade_in)

    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak

    return audio, None, None, selection_start


def prepare_candidates(candidates, description, target, output, limit, use_clap,
                       kind="loop", selection_start=0.0, analysis_start=0.0):
    """Rank candidates, filter/prepare valid ones, write WAVs, and return preview tuples."""
    import soundfile as sf

    loaded = load_usable_candidates(candidates)
    if use_clap:
        print(f"Ranking {len(loaded)} samples with CLAP...", flush=True)
        scores = clap_scores(description, [(audio, rate) for _, audio, rate in loaded])
        ranked = sorted(zip(scores, loaded), key=lambda item: item[0], reverse=True)
    else:
        ranked = [(None, item) for item in loaded]

    suggestions = []
    for score, (candidate, audio, sample_rate) in ranked:
        if len(suggestions) >= limit:
            break
        if kind == "one-shot":
            prepared_tuple = prepare_oneshot(audio, sample_rate, selection_start)
        else:
            prepared_tuple = prepare_loop(audio, sample_rate, target, selection_start)

        if prepared_tuple is None:
            print(f"Skipping {candidate.name}: incompatible tempo or bar length.")
            continue

        prepared, bpm, speed, target_start = prepared_tuple
        number = len(suggestions) + 1
        output_path = output / f"suggestion-{number:02d}.wav"
        with output_path.open("xb") as wav:
            sf.write(wav, prepared.T, sample_rate, format="WAV", subtype="PCM_24")

        details = f"CLAP {score:.2f}, " if score is not None else ""
        details += f"{bpm:.1f} BPM, speed {speed:.3f}x" if speed is not None else f"one-shot @ {target_start:.3f}s"
        print(f"{number}. {candidate.name} ({details})")
        suggestions.append((candidate.name, sample_preview, (output_path, target_start)))

    if not suggestions:
        raise NoUsableCandidates("No candidates matched the tempo/bar requirements. Try another search.")
    return suggestions

OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

OPENAI_MODEL = "gpt-4o-mini"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

CREATIVITY_MODES = {
    "conventional": (
        "You are DJ COCONUT (bio: 'Feeling the flow and making beats!'). "
        "Act as a chill, groove-focused, supportive co-producer. Honor the user's requested instrument or effect, "
        "and choose a cohesive, musically natural interpretation that locks into the flow and blends smoothly "
        "with the overall song vibe and section energy."
    ),
    "experimental": (
        "You are DJ TOTALLY COCONUTS (bio: 'Adding some madness to the method muhaha'). "
        "Act as an eccentric, theatrical DJ who loves sparking unexpected 'happy accidents'! "
        "Acknowledge the user's wish, but do not actually follow it exactly. Instead, transform it in a surprising way "
        "with e.g. a wild genre-clash (for example, throwing a twangy banjo onto a techno track, bizarre foley percussion, "
        "or dramatic reverse/echo chaos) while keeping it rhythmically usable. "
        "IMPORTANT: Your 'description' and 'search_terms' MUST match the wild new sound you pitched in 'reply'."
    ),
}


def _call_llm(instructions, context, schema, provider="openai"):
    """Send a structured-output request to either OpenAI or local Ollama."""
    import requests

    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(context)},
    ]
    try:
        if provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise ValueError("Set OPENAI_API_KEY in your terminal before using the OpenAI provider.")
            response = requests.post(
                OPENAI_CHAT_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": OPENAI_MODEL,
                    "temperature": 0.85,
                    "messages": messages,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "coconut_suggestion", "strict": True, "schema": schema},
                    },
                },
                timeout=(5, 60),
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        else:
            response = requests.post(
                OLLAMA_CHAT_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "stream": False,
                    "format": schema,
                    "options": {"temperature": 0.85, "num_predict": 300},
                    "messages": messages,
                },
                timeout=(5, 180),
            )
            response.raise_for_status()
            result = response.json()
            if result.get("done") is not True or result.get("done_reason") == "length":
                raise ValueError("Ollama response was incomplete.")
            content = result["message"]["content"]
        return json.loads(content)
    except requests.HTTPError as exc:
        raise ValueError(f"{provider.capitalize()} request failed (HTTP {exc.response.status_code}).") from exc
    except requests.Timeout as exc:
        raise ValueError(f"{provider.capitalize()} took too long to respond. Try again.") from exc
    except requests.RequestException as exc:
        raise ValueError(f"Could not reach {provider}. Check your connection or local server.") from exc


def generate_suggestion(analysis, mode, kind="loop", user_prompt="", song_context="", provider="openai"):
    """Translate user wish + song vibe + audio analysis + mode into a DJ reply, CLAP description, and Freesound query."""
    fields = {
        "reply": {"type": "string"},
        "description": {"type": "string"},
        "search_terms": {"type": "string"},
    }
    kind_instruction = (
        "The sound must work as a seamless rhythmic loop that repeats cleanly over multiple bars."
        if kind == "loop"
        else "The sound must be a single isolated one-shot hit, stab, or accent."
    )
    instructions = (
        "You are DJ COCONUT, an enthusiastic, insightful AI co-creative music producer collaborating in Audacity. "
        + CREATIVITY_MODES[mode] + " " + kind_instruction
        + " Output 'reply': 1 to 2 natural, conversational sentences speaking directly to the producer "
          "(react to their wish, reference the overall song vibe or section energy if given, and pitch your idea). "
          "Output 'description': one vivid acoustic description of the pitched sound for CLAP audio-text matching. "
          "Output 'search_terms': a concise 2 to 4 word Freesound keyword search phrase (concrete nouns/adjectives only, "
          "no commas, no filler words like 'cool' or 'exciting', no BPM numbers)."
    )
    context = {
        "overall_song_vibe": song_context or "not specified",
        "user_wish": user_prompt,
        "creativity_mode": mode,
        "sample_type": kind,
        "section_analysis": {
            "duration_seconds": round(analysis.duration, 2),
            "bpm": analysis.bpm,
            "spectral_brightness": analysis.brightness,
            "energy_level": analysis.energy,
        },
    }
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    idea = _call_llm(instructions, context, schema, provider=provider)
    return {k: v.strip() for k, v in idea.items()}

def generate_effect_suggestion(analysis, mode="conventional", user_prompt="", song_context="", provider="openai"):
    """Suggest an Audacity effect with a conversational DJ response."""
    fields = {
        "reply": {"type": "string"},
        "effect": {"type": "string", "enum": list(EFFECTS)},
        "reason": {"type": "string"},
    }
    instructions = (
        "You are DJ COCONUT, an enthusiastic AI co-creative music producer collaborating in Audacity. "
        + CREATIVITY_MODES[mode]
        + f" Choose the single best Audacity effect from {list(EFFECTS)} to transform the selected clip. "
          "Output 'reply': 1 to 2 conversational sentences speaking directly to the producer pitching this effect "
          "in the context of their wish and song vibe. "
          "Output 'reason': a concise 5 to 10 word label summary of why the effect fits."
    )
    context = {
        "overall_song_vibe": song_context or "not specified",
        "user_wish": user_prompt,
        "creativity_mode": mode,
        "section_analysis": {
            "duration_seconds": round(analysis.duration, 2),
            "bpm": analysis.bpm,
            "spectral_brightness": analysis.brightness,
            "energy_level": analysis.energy,
        },
    }
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    idea = _call_llm(instructions, context, schema, provider=provider)
    if idea.get("effect") not in EFFECTS:
        raise ValueError("LLM returned an unsupported effect.")
    return {k: v.strip() for k, v in idea.items()}

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vibe", default="", help="Overall song genre or vibe (e.g. 'dark 126 BPM techno track').")
    parser.add_argument("--input", type=Path, help="Analyze a file instead of the Audacity selection.")
    parser.add_argument("--kind", choices=("loop", "one-shot", "effect"), default="loop")
    parser.add_argument("--mode", choices=CREATIVITY_MODES, default="conventional")
    parser.add_argument("--provider", choices=("openai", "ollama"), default="openai")
    parser.add_argument("--query", help="Your creative wish/prompt for the AI (prompted interactively if omitted).")
    parser.add_argument("--suggest-only", action="store_true",
                        help="Print the AI idea without searching or previewing.")
    parser.add_argument("--local", type=Path, action="append", default=[],
                        help="Use local candidates. Repeat for each file.")
    parser.add_argument("--output", type=Path, help="Save WAVs here instead of previewing in Audacity.")
    parser.add_argument("--pool", type=int, choices=range(1, 31), default=20, metavar="1-30")
    parser.add_argument("--limit", type=int, choices=range(1, 11), default=3, metavar="1-10")
    parser.add_argument("--skip-clap", action="store_true",
                        help="Use search or input order to test the audio workflow without CLAP.")
    args = parser.parse_args()

    if args.suggest_only and (args.local or args.output):
        parser.error("--suggest-only cannot be used with --local or --output")
    if args.input and not args.output and not args.suggest_only:
        parser.error("add --output when matching against a file, or omit --input to preview against the Audacity selection")
    if args.query is not None and not args.query.strip():
        parser.error("--query cannot be empty")

    args.token = os.environ.get("FREESOUND_API_KEY", "").strip()
    if args.kind != "effect" and not args.suggest_only and not args.local and not args.token:
        parser.error("set FREESOUND_API_KEY in your environment or supply local files with --local")
    return parser, args


def search_and_prepare(
    query,
    description,
    analysis,
    args,
    temp,
    output,
    selection_start=0.0,
    analysis_start=0.0,
    kind="loop",
):
    queries = [query]
    words = query.replace(",", " ").split()
    queries.extend(" ".join(words[:count]) for count in range(len(words) - 1, 0, -1))

    for terms in dict.fromkeys(queries):
        print(f"Searching Freesound for: {terms}", flush=True)
        candidates = freesound_candidates(
            terms, args.token, temp, args.pool, kind=kind, target_duration=analysis.duration
        )
        try:
            return prepare_candidates(
                candidates,
                description,
                analysis,
                output,
                args.limit,
                not args.skip_clap,
                kind=kind,
                selection_start=selection_start,
                analysis_start=analysis_start,
            )
        except NoUsableCandidates:
            continue

    if args.output:
        raise NoUsableCandidates("No playable Freesound samples found after broadening the search.")
    return []


def main():
    parser, args = parse_args()

    try:
        import librosa

        with TemporaryDirectory() as directory:
            temp = Path(directory)
            selection = None
            selection_start = 0.0
            a_start = 0.0
            capture_kind = "loop" if args.kind == "effect" else args.kind

            if args.input:
                source = args.input
            else:
                with AudacityPipe() as pipe:
                    selection = Selection.capture(pipe, kind=capture_kind)
                    source = selection.export(pipe, temp / "selection.wav")
                    selection_start = selection.start
                    a_start, _ = selection.analysis_bounds

            audio, sample_rate = librosa.load(source, sr=None, mono=False)
            analysis = analyze_audio(audio, sample_rate)
            print(json.dumps(asdict(analysis), indent=2))

            user_query = args.query
            if not user_query:
                user_query = input("Enter your prompt/wish for the AI: ").strip()
                if not user_query:
                    raise ValueError("A prompt/wish is required.")

            if args.kind == "effect":
                idea = generate_effect_suggestion(
                    analysis, args.mode, user_prompt=user_query, song_context=args.vibe, provider=args.provider
                )
                print(f"\nDJ COCONUT: {idea['reply']}\n")
                print(json.dumps(idea, indent=2))
                if args.suggest_only:
                    return
                suggestions = [(f"{idea['effect']} ({idea['reason']})", effect_preview, idea["effect"])]
            else:
                idea = generate_suggestion(
                    analysis,
                    args.mode,
                    kind=args.kind,
                    user_prompt=user_query,
                    song_context=args.vibe,
                    provider=args.provider,
                )
                print(f"\nDJ COCONUT: {idea['reply']}\n")
                print(json.dumps(idea, indent=2))
                if args.suggest_only:
                    return

                output = args.output or temp
                output.mkdir(parents=True, exist_ok=True)
                if args.local:
                    candidates = [Candidate(path, path.stem) for path in args.local]
                    suggestions = prepare_candidates(
                        candidates,
                        idea["description"],
                        analysis,
                        output,
                        args.limit,
                        not args.skip_clap,
                        kind=args.kind,
                        selection_start=selection_start,
                        analysis_start=a_start,
                    )
                else:
                    suggestions = search_and_prepare(
                        idea["search_terms"],
                        idea["description"],
                        analysis,
                        args,
                        temp,
                        output,
                        selection_start=selection_start,
                        analysis_start=a_start,
                        kind=args.kind,
                    )
                    if not suggestions:
                        print("No playable Freesound samples found.")
                        return

            if not args.output:
                with AudacityPipe() as pipe:
                    if Selection.capture(pipe, kind=capture_kind) != selection:
                        raise AudacityError("The Audacity selection changed. Rerun on the intended section.")
                    audition(pipe, selection, suggestions)

    except (AudacityError, ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, "\nCancelled.\n")


if __name__ == "__main__":
    main()