# VO Auto-Editor Pipeline

## What it does

1. You drop an audio file into a folder
2. It transcribes the recording locally on your GPU
3. It sends the transcript to Claude, which finds bad takes, silences, and suggests sound effects
4. It opens REAPER and applies all the edits automatically — cuts, spaces clips, places markers
5. You come back to a clean, edited session ready for final review

---

## Steps to run it

### One-time setup

1. Install dependencies:
   ```
   pip install faster-whisper PyMuPDF anthropic requests watchdog colorama
   ```

2. Set your Anthropic API key as a permanent Windows environment variable:
   - Search Windows → "Environment Variables" → "Edit system environment variables"
   - Click "Environment Variables" → "New" under User variables
   - Name: `ANTHROPIC_API_KEY` — Value: your key from console.anthropic.com

3. Enable REAPER's web interface:
   - REAPER → Preferences → Control/OSC/Web → Web browser interface → enable → port 8080

### Every workday

1. Open REAPER
2. Open a terminal and run:
   ```
   cd C:\Users\ricar\VibeCode\voice-auto-editor
   python watcher.py
   ```
3. Drop your audio file into the `inbox\` folder
4. Watch the logs — the pipeline runs automatically
5. Press `Ctrl+C` when done for the day
