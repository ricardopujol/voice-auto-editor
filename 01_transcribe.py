"""
01_transcribe.py — Stage 1 of the Spanish voiceover post-production pipeline.

Transcribes an audio file using faster-whisper (large-v3, CUDA, float16) with
word-level timestamps, and extracts the reference script lines from a PDF.

Outputs:
  <basename>_transcript.json  — structured transcription with flat words list
  <basename>_script.txt       — one script line per line, order preserved
"""

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Dependency guard: give the user an actionable message instead of a raw
# ImportError when the optional heavy dependencies are missing.
# ---------------------------------------------------------------------------
try:
    import fitz  # PyMuPDF
except ImportError:
    print(
        "ERROR: PyMuPDF is not installed. Run: pip install PyMuPDF",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from faster_whisper import WhisperModel
except ImportError:
    print(
        "ERROR: faster-whisper is not installed. Run: pip install faster-whisper",
        file=sys.stderr,
    )
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe a Spanish voiceover audio file and extract the PDF script."
    )
    parser.add_argument(
        "audio_path",
        type=Path,
        help="Path to the input audio file (WAV, MP3, FLAC, etc.)",
    )
    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the source PDF script",
    )
    return parser.parse_args()


def validate_inputs(audio_path: Path, pdf_path: Path) -> None:
    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)
    if not pdf_path.exists():
        print(f"ERROR: PDF file not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)


def load_model() -> WhisperModel:
    print("Loading faster-whisper model (large-v3, CUDA, float16)...")
    try:
        model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    except Exception as exc:
        print(
            f"ERROR: Failed to load the Whisper model. "
            f"Ensure a CUDA-capable GPU is available and the correct drivers are installed.\n"
            f"Detail: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
    print("Model loaded.")
    return model


def transcribe(model: WhisperModel, audio_path: Path) -> dict:
    print(f"Transcribing: {audio_path.name} ...")
    segments_iter, info = model.transcribe(
        str(audio_path),
        language="es",
        beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={
            "threshold": 0.35,
            "min_silence_duration_ms": 300,
        },
    )

    flat_words = []
    structured_segments = []

    for segment in segments_iter:
        seg_words = []
        for w in (segment.words or []):
            word_entry = {
                "word": w.word,
                "start": round(float(w.start), 4),
                "end": round(float(w.end), 4),
                "probability": round(float(w.probability or 0.0), 6),
            }
            flat_words.append(word_entry)
            seg_words.append(word_entry.copy())

        structured_segments.append(
            {
                "id": int(segment.id),
                "start": round(float(segment.start), 4),
                "end": round(float(segment.end), 4),
                "text": segment.text.strip(),
                "words": seg_words,
            }
        )

    # Derive duration from the last word's end timestamp rather than file
    # metadata, which can be inaccurate for variable-bitrate files.
    duration = (
        round(float(flat_words[-1]["end"]), 4)
        if flat_words
        else round(float(info.duration), 4)
    )
    language = str(info.language)

    print(
        f"Transcription complete. "
        f"Duration: {duration}s, Language detected: {language}, "
        f"Segments: {len(structured_segments)}, Words: {len(flat_words)}"
    )

    if not flat_words:
        print(
            "WARNING: No words were transcribed. The audio may be silent or corrupted. "
            "Downstream analysis will receive an empty transcript.",
            file=sys.stderr,
        )

    return {
        "audio_file": audio_path.name,
        "duration_seconds": duration,
        "language": language,
        "words": flat_words,
        "segments": structured_segments,
    }


def extract_pdf_lines(pdf_path: Path) -> list[str]:
    print(f"Parsing PDF script: {pdf_path.name} ...")
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        print(f"ERROR: Could not open PDF '{pdf_path}': {exc}", file=sys.stderr)
        sys.exit(1)

    lines = []
    for page in doc:
        text = page.get_text()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                lines.append(stripped)

    # Save page_count before closing the document; accessing attributes on a
    # closed fitz.Document is undefined behaviour in some PyMuPDF versions.
    page_count = doc.page_count
    doc.close()

    print(f"PDF parsed. Pages: {page_count}, Non-empty lines: {len(lines)}")

    if not lines:
        print(
            f"WARNING: No extractable text found in '{pdf_path.name}'. "
            "The PDF may be a scanned image. The output _script.txt will be empty. "
            "Downstream analysis will receive no reference script.",
            file=sys.stderr,
        )

    return lines


def write_outputs(
    audio_path: Path,
    transcript: dict,
    script_lines: list[str],
) -> None:
    base = audio_path.parent / audio_path.stem

    transcript_path = base.with_name(audio_path.stem + "_transcript.json")
    script_path = base.with_name(audio_path.stem + "_script.txt")

    try:
        print(f"Writing transcript JSON: {transcript_path}")
        transcript_path.write_text(
            json.dumps(transcript, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"Writing script text: {script_path}")
        script_path.write_text(
            "\n".join(script_lines) + "\n" if script_lines else "",
            encoding="utf-8",
        )
    except PermissionError as exc:
        print(
            f"ERROR: Permission denied while writing output files. "
            f"Check that the directory '{audio_path.parent}' is writable.\n"
            f"Detail: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
    except OSError as exc:
        print(
            f"ERROR: Failed to write output files: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Output files written successfully.")


def main() -> None:
    args = parse_args()
    audio_path: Path = args.audio_path.resolve()
    pdf_path: Path = args.pdf_path.resolve()

    validate_inputs(audio_path, pdf_path)

    model = load_model()
    transcript = transcribe(model, audio_path)
    script_lines = extract_pdf_lines(pdf_path)
    write_outputs(audio_path, transcript, script_lines)

    print("Stage 1 complete.")
    sys.exit(0)


if __name__ == "__main__":
    main()
