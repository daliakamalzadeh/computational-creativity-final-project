# COCONUT

Preview Freesound samples over a section of your song in Audacity.

## Run the demo on Windows

1. Use **Python 3.12** and **Audacity 3.7.8**. In Audacity, enable **mod-script-pipe** under **Edit → Preferences → Modules**, then restart Audacity.
2. Open a copy of `Practice Track A (126BPM).aup3` as your only open project and highlight 5–10 seconds of audio.
3. Get a [Freesound API key](https://freesound.org/apiv2/apply) from the **Client secret/Api key** column. Run the following in PowerShell from this folder and paste the key when prompted.

```powershell
py -3.12 -m pip install -r requirements-clap.txt
$env:FREESOUND_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Paste your Freesound API key" -AsSecureString)).Password
py -3.12 .\main.py --query "A short, dry shaker loop with steady eighth notes" --search "shaker loop"
```

CLAP downloads its model on the first run. When **Preview** appears, press **Space** in Audacity to listen. Stop playback before typing a number to jump to that result, **P** for the previous one, **K** to keep or **Q** to stop. Save in Audacity to keep your edits.

## Quick test without an API key

Use the same Audacity setup and selection. This uses the bundled Track B as a demo sample.

```powershell
python -m pip install -r requirements.txt
python .\main.py --query "rhythmic accompaniment" --local "Practice Track B (125BPM).wav" --skip-clap
```
## AI suggestions

Install and start [Ollama for Windows](https://ollama.com/download/windows), then download the local model once:

```powershell
ollama pull qwen2.5:3b
```

Leave Ollama running. Set the Freesound key as above, highlight a section in Audacity, and run one of these commands:

```powershell
py -3.12 .\main.py --mode conventional
py -3.12 .\main.py --mode experimental
```

Run one mode at a time. Conventional favors familiar sounds. Experimental favors unusual sounds or rhythms. Both use the same local model with duration, tempo and up to 32 beat times. Suggestion generation needs no API key. The AI's description goes to CLAP and its keywords go to Freesound. The suggested fade is the last item in the list.

Add `--suggest-only` to print the AI idea without Freesound. Add `--input "Practice Track A (126BPM).wav"` with it to try this without Audacity.

## Web page

Set the Freesound key as above, highlight a section in Audacity, and run:

```powershell
py -3.12 .\web.py
```

Your browser opens the COCONUT page. Choose your own description or an AI mode, click **Search**, and use **Play**, **Keep** and **Discard** on each result. The **Why these suggestions** box shows the description and search words that were used, the detected tempo and, in AI modes, the reason for the suggested fade. Each sample shows its CLAP match score, how much it was stretched, and its Freesound author and license.

After you **Keep** a sample you can **Repeat** it over the rest of the song. COCONUT shortens the loop to whole bars (4/4) so every copy stays on the beat. Enter an end time, or leave it empty for the end of the song, and choose *every loop* or *every other loop*. Repeating again replaces the earlier repeats.

Click **Done** when you are finished, and press **Ctrl+C** in the terminal to stop the page.
