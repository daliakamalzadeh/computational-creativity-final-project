# DJ COCONUT

An AI co-creative music production partner for **Audacity**. Highlight a section of your track in Audacity, choose a co-creative DJ persona in the browser studio, describe your musical wish, and audition tempo-matched loops, one-shots, or audio effects directly in your timeline.

---

## Project Structure

* `web.py` & `web.html` — Local HTTP server (`http://127.0.0.1:8000`) and Studio Chat / Producer Contact Book web interface.
* `main.py` — Core audio analysis (`librosa`), LLM ideation (OpenAI / Ollama), Freesound retrieval, `CLAP` audio-text ranking, beat/bar alignment, and CLI entry point.
* `audacity_workflow.py` — Named-pipe bridge (`mod-script-pipe`) to Audacity for reading/restoring selections, exporting WAV segments, and non-destructively previewing samples and effects.
* `requirements-clap.txt` — Full Python dependencies (includes `torch` and `transformers` for semantic CLAP ranking).
* `requirements.txt` — Lightweight dependencies for offline testing without CLAP.
* `Practice Track A (126BPM).aup3` & `Practice Track B (125BPM).wav` — Bundled practice audio files for testing.

---

## 1. System Requirements & Installation

1. **Python 3.12** and **Audacity 3.7.8** (or newer 3.x).
2. **Enable Audacity Scripting:**
   * Open Audacity and go to **Edit → Preferences → Modules** (on macOS: **Audacity → Settings → Modules**).
   * Set **mod-script-pipe** to **Enabled**, click **OK**, and **restart Audacity**.
3. **Install Python dependencies** from this project folder:

```powershell
py -3.12 -m pip install -r requirements-clap.txt
```

*(On macOS/Linux, replace `py -3.12` with `python3.12` or `python3`. On the first sample search, Hugging Face will automatically download the `laion/clap-htsat-unfused` model.)*

---

## 2. API Keys & AI Provider Setup

### Freesound API Key (Required for Loop & One-Shot searches)
Create a free account and request an API key at [Freesound APIv2 Apply](https://freesound.org/apiv2/apply) (copy the key from the **Client secret / Api key** column). Set it in your PowerShell session before starting the app:

```powershell
$env:FREESOUND_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Paste your Freesound API key" -AsSecureString)).Password
```

*(On macOS/Linux: `export FREESOUND_API_KEY="your_key_here"`)*

### AI Provider Setup (OpenAI or Local Ollama)
You can switch between **OpenAI** and **Ollama** directly in the web GUI:

* **Option A — OpenAI (`gpt-4o-mini`, Default):**
  Set your OpenAI API key in the same terminal session:
  ```powershell
  $env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Paste your OpenAI API key" -AsSecureString)).Password
  ```

* **Option B — Local Ollama (`qwen2.5:3b`, No OpenAI key required):**
  Install [Ollama](https://ollama.com/download), pull the model once, and leave Ollama running in the background:
  ```powershell
  ollama pull qwen2.5:3b
  ```

---

## 3. Running & Using the Studio GUI (Primary Workflow)

1. Open **one** project in Audacity (for example, a copy of `Practice Track A (126BPM).aup3`).
2. With your environment variables set in the terminal, start the web application:

```powershell
py -3.12 .\web.py
```

Your browser will automatically open **`http://127.0.0.1:8000`**.

### How to Collaborate in the Studio

1. **Pick a Producer Contact (Creativity Mode):**
   * **DJ COCONUT** (*"Feeling the flow and making beats!"*) — **Conventional mode.** Interprets your prompt faithfully and suggests cohesive layers or effects that blend naturally with your track.
   * **DJ TOTALLY COCONUTS** (*"Adding some madness to the method muhaha"*) — **Experimental mode.** Acts as a lateral-thinking co-creator, pitching surprising twists and bold genre-clashes while keeping things rhythmically usable.
2. **Set the Overall Track / Project Vibe:**
   * Enter a persistent description of your song at the top (e.g., *"Driving 126 BPM dark warehouse techno track"*) so the AI understands your overall musical direction across turns.
3. **Highlight Audio in Audacity:**
   * Drag across an audio track in Audacity to highlight a time range. *(A highlighted audio selection is required for all three actions so the system can measure local BPM, spectral brightness, and energy.)*
4. **Choose an Action & Enter Your Wish:**
   * **Loop (selection):** Translates your wish + audio analysis into Freesound keywords, ranks candidates with CLAP, time-stretches matching loops to your track's BPM (`0.75x–1.33x`), filters for clean `1/2/4/8`-bar lengths, and tiles/beat-aligns the loop across your entire selection.
   * **One-Shot (start):** Searches short hits (`0.2–4s`), trims leading silence, and places the single hit at the start of your selection.
   * **Effect (clip):** Analyzes your highlighted clip and recommends one of 18 built-in Audacity effects (echo, slapback delay, reverb, low-pass/high-pass filters, bass/treble EQ, phaser, wah-wah, tremolo, overdrive/fuzz distortion, compressor, normalize, invert, reverse, fade-in, fade-out).
5. **Audition, Edit & Keep:**
   * Click **Play** on any suggestion in the DJ's chat bubble to preview it live in Audacity, then click **Keep** or **Discard**.
   * On **Effect** suggestions, click **Edit** to adjust parameter sliders directly in the browser (**Apply & Play**), or click **Hand off to Audacity** to restore your selection and tweak the effect manually in Audacity's native Effect menu.
   * Click **Show system details & logs** inside any DJ message to inspect the `librosa` analysis, generated queries, and CLAP scores, or open the **History** tab to review past turns.
   * Click **Finish review** when done, save your project in Audacity, and press **Ctrl+C** in the terminal to shut down the server.

---

## 4. Command-Line Interface (`main.py`) & Offline Test

All features are also available directly via the terminal:

```powershell
# Loop suggestion with OpenAI (default)
py -3.12 .\main.py --kind loop --mode conventional --vibe "126 BPM house track" --query "funky bassline groove"

# Experimental one-shot with local Ollama
py -3.12 .\main.py --kind one-shot --mode experimental --provider ollama --query "metallic percussive hit"

# Effect suggestion on the highlighted Audacity clip
py -3.12 .\main.py --kind effect --mode experimental --query "spooky transition"
```

When prompted in the terminal, press **Space** in Audacity to listen, stop playback, and enter a suggestion number (`1–3`), `P` (previous), `K` (keep), or `Q` (quit).

### Quick Offline Test (No API Keys Required)
To verify the Audacity pipe and beat-alignment pipeline without Freesound, OpenAI, or CLAP:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 .\main.py --query "rhythmic accompaniment" --local "Practice Track B (125BPM).wav" --skip-clap
```

---

## Troubleshooting

* **`Open one project in Audacity, enable mod-script-pipe...`:** Ensure only **one** Audacity project window is open, `mod-script-pipe` is set to **Enabled** under **Edit → Preferences → Modules**, and Audacity has been restarted.
* **`Highlight a time range on an audio track in Audacity first`:** Make sure you have dragged a selection on a waveform track (not just placed a single cursor or selected only a label track).
* **`No candidates matched the tempo/bar requirements`:** In **Loop** mode, clips outside `0.75x–1.33x` of your track's BPM or not close to `1, 2, 4, or 8` bars are filtered out automatically. Try broadening your prompt or switching to **One-Shot**.