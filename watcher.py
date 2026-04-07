"""
watcher.py — File watcher orchestrator for the VO Auto-Editor pipeline.

Monitors inbox/ for new audio files (.wav, .mp3, .flac) and runs:
  1. 01_transcribe.py  <audio_path>      <pdf_path>
  2. 02_analyze.py     <transcript_path> <script_path>
  3. 03_reaper_apply.py <audio_path>     <analysis_path>
"""

import socket
import sys
import time
import datetime
import threading
import subprocess
from pathlib import Path

import colorama
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# ---------------------------------------------------------------------------
# Pipeline concurrency guard
# ---------------------------------------------------------------------------
_pipeline_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Colorama setup
# ---------------------------------------------------------------------------
colorama.init(autoreset=True)

GREEN  = colorama.Fore.GREEN
YELLOW = colorama.Fore.YELLOW
RED    = colorama.Fore.RED
CYAN   = colorama.Fore.CYAN
BOLD   = colorama.Style.BRIGHT
RESET  = colorama.Style.RESET_ALL

# ---------------------------------------------------------------------------
# Hardcoded paths
# ---------------------------------------------------------------------------
INBOX_DIR   = Path("C:/Users/ricar/VibeCode/voice-auto-editor/inbox")
SCRIPTS_DIR = Path("C:/Users/ricar/VibeCode/voice-auto-editor")
PDF_PATH    = Path("C:/Users/ricar/VibeCode/voice-auto-editor/AUDIOCUENTOS MINDFULMAMAS.pdf")

AUDIO_SUFFIXES   = {".wav", ".mp3", ".flac"}
OUTPUT_MARKERS   = ("_transcript", "_script", "_analysis")


# ---------------------------------------------------------------------------
# Logging helper
# ---------------------------------------------------------------------------

def log(emoji: str, msg: str, color: str = "") -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"{colorama.Fore.WHITE}[{ts}] {color}{emoji}  {msg}{RESET}")


# ---------------------------------------------------------------------------
# REAPER availability check
# ---------------------------------------------------------------------------

def is_reaper_running() -> bool:
    """Check if REAPER process is running AND the web interface is responding on port 8080."""
    result = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq reaper.exe"],
        capture_output=True, text=True
    )
    if "reaper.exe" not in result.stdout.lower():
        return False
    # Process is running — also verify the web interface port is open.
    # REAPER can be running with the web interface disabled, which would cause
    # 03_reaper_apply.py to fail silently after the process check passes.
    try:
        with socket.create_connection(("localhost", 8080), timeout=1):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_step(step_num: int, total: int, label: str, cmd: list[str]) -> bool:
    """Run a single pipeline step. Returns True on success, False on failure."""
    log("🔄", f"Running Step {step_num}/{total}: {label}...", CYAN)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        log("❌", f"Step {step_num}/{total} FAILED (exit code {result.returncode}). Stopping pipeline.", RED + BOLD)
        return False
    log("✅", f"Step {step_num}/{total} complete.", GREEN)
    return True


def run_pipeline(audio_path: Path) -> None:
    """Run the full three-step pipeline for a single audio file."""
    # Thread safety: Watchdog fires on_created from a background thread.
    # If two files arrive simultaneously, reject the second rather than run
    # two pipeline instances concurrently (which would corrupt the REAPER
    # project and interleave log output).
    if not _pipeline_lock.acquire(blocking=False):
        log("⏳", f"Pipeline busy — skipping: {audio_path.name} (re-drop the file to retry)", YELLOW)
        return

    try:
        _run_pipeline_inner(audio_path)
    finally:
        _pipeline_lock.release()


def _run_pipeline_inner(audio_path: Path) -> None:
    """Inner pipeline logic — called only when the concurrency lock is held."""
    # Race condition guard: on Windows, Watchdog's on_created fires as soon as
    # the OS creates the file entry, which may be before the copy is complete.
    # Wait briefly so 01_transcribe.py never opens a partially-written file.
    log("⏳", "Waiting 2s for file write to complete...", YELLOW)
    time.sleep(2)

    stem = audio_path.stem
    base = audio_path.parent

    transcript_path = base / f"{stem}_transcript.json"
    script_path     = base / f"{stem}_script.txt"
    analysis_path   = base / f"{stem}_analysis.json"

    log("🎙️", f"New file detected: {audio_path.name}", CYAN + BOLD)

    # Step 1 — Transcription (smart resume)
    if transcript_path.exists() and script_path.exists():
        log("⏭️", "Step 1/3 skipped — transcript already exists.", YELLOW)
    else:
        ok = run_step(
            1, 3, "Transcription",
            [sys.executable, str(SCRIPTS_DIR / "01_transcribe.py"),
             str(audio_path), str(PDF_PATH)],
        )
        if not ok:
            return

    # Step 2 — Analysis (smart resume)
    if analysis_path.exists():
        log("⏭️", "Step 2/3 skipped — analysis already exists.", YELLOW)
    else:
        ok = run_step(
            2, 3, "Analysis",
            [sys.executable, str(SCRIPTS_DIR / "02_analyze.py"),
             str(transcript_path), str(script_path)],
        )
        if not ok:
            return

    # Step 3 — Reaper apply (always runs; check REAPER is open first)
    if not is_reaper_running():
        print()
        print(RED + BOLD + "█" * 50)
        print(RED + BOLD + "█                                                █")
        print(RED + BOLD + "█        🚨  OPEN REAPER MF!  🚨                 █")
        print(RED + BOLD + "█                                                █")
        print(RED + BOLD + "█" * 50)
        print()
        print(YELLOW + "Waiting for REAPER to open on port 8080...")
        print(YELLOW + "Make sure the web interface is enabled:")
        print(YELLOW + "  REAPER → Preferences → Control/OSC/Web → Web browser interface")
        print(YELLOW + "  Check 'Enable', set port to 8080, click OK.")
        print()
        print(CYAN + "Press " + BOLD + "S" + RESET + CYAN + " then Enter to skip this file, or just open REAPER.")
        print()

        cancelled = threading.Event()

        def wait_for_input():
            val = input()
            if val.strip().upper() == "S":
                cancelled.set()

        t = threading.Thread(target=wait_for_input, daemon=True)
        t.start()

        while not is_reaper_running() and not cancelled.is_set():
            time.sleep(3)

        if cancelled.is_set():
            log("⏭️", "Skipping REAPER step for this file. You can run 03_reaper_apply.py manually later.", YELLOW)
            return
        else:
            log("✅", "REAPER detected! Continuing...", GREEN)
            print()

    ok = run_step(
        3, 3, "Reaper Apply",
        [sys.executable, str(SCRIPTS_DIR / "03_reaper_apply.py"),
         str(audio_path), str(analysis_path)],
    )
    if not ok:
        return

    log("🎉", f"Pipeline complete for: {audio_path.name}", GREEN + BOLD)


# ---------------------------------------------------------------------------
# Watchdog event handler
# ---------------------------------------------------------------------------

class AudioHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return

        audio_path = Path(event.src_path)

        # Only process recognised audio suffixes
        if audio_path.suffix.lower() not in AUDIO_SUFFIXES:
            return

        # Ignore pipeline output files
        if any(marker in audio_path.stem for marker in OUTPUT_MARKERS):
            return

        run_pipeline(audio_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Startup banner
    print(f"\n{BOLD}{CYAN}╔══════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}║   🎙️   VO Auto-Editor Pipeline  |  Watching...   ║{RESET}")
    print(f"{BOLD}{CYAN}║   Drop audio files into the inbox to begin.      ║{RESET}")
    print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════╝{RESET}")
    print(f"{YELLOW}Inbox: {INBOX_DIR}{RESET}")
    print(f"{YELLOW}Press Ctrl+C to stop.{RESET}\n")

    # Ensure inbox directory exists
    INBOX_DIR.mkdir(parents=True, exist_ok=True)

    # Set up and start the observer
    observer = Observer()
    observer.schedule(AudioHandler(), str(INBOX_DIR), recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print(f"\n{BOLD}{YELLOW}Shutting down watcher...{RESET}")
        observer.stop()

    observer.join()
    print(f"{BOLD}{GREEN}Watcher stopped. Goodbye.{RESET}")
