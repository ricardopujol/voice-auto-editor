#!/usr/bin/env python3
"""
Stage 2: Analyze transcript against reference script using Claude API.

Reads:
  <basename>_transcript.json
  <basename>_script.txt

Writes:
  <basename>_analysis.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import anthropic


SYSTEM_PROMPT = """\
You are an expert audio editor and post-production supervisor for a Spanish-language children's audiobook studio.

You will be given:
1. A reference script (the intended narration, line by line)
2. A transcript of the actual recording (with timestamps)

Your task is to produce a structured edit list to clean up the recording. Follow these rules precisely:

RETAKE DETECTION:
- Compare each transcript segment to the reference script lines.
- When a narrator restarts a line, you will see the same script line covered by multiple segments in sequence. The LAST segment covering that line is always the keeper — every earlier attempt is a bad take.
- Example: if segments [3], [7], and [11] all cover script LINE 4, then [3] and [7] are bad takes and [11] is the correct take. Mark [3] and [7] for deletion. Never mark [11].
- This rule holds no matter how many times the narrator repeated the line (2, 3, 4+ times). Only the chronologically last attempt survives.
- IMPORTANT — ambiguous cases: Sometimes a narrator re-reads a line not because of a mistake but for expressive variation (choosing a different tone or pace). If you are not certain whether an earlier segment is a genuine bad take or an intentional expressive re-read, do NOT mark it for deletion. Assign confidence < 0.60 on any edit you are unsure about. When in doubt, leave it in — the operator will review low-confidence edits manually.
- Use the word-timing index to refine cut boundaries: prefer ending a bad-take cut at the timestamp of the last word of that segment rather than the segment's end timestamp, so you avoid clipping into the following silence or next segment.

SILENCE DETECTION:
- Identify inter-sentence gaps longer than 2.5 seconds that fall BETWEEN script lines (not within a take, not a mid-breath pause, not a deliberate dramatic pause within a sentence).
- A professional children's audiobook narrator naturally pauses 1.5–2.0 seconds between sentences for pacing. Do NOT flag those. Only flag gaps of 2.5 seconds or more, which indicate the narrator stopped to look at the script, recover from a flub, or wait before a retake.
- Mark flagged silences for deletion. Use the start and end of the gap as the cut boundaries.

CONFIDENCE SCORING:
- Write the `reason` field first. Describe concrete evidence: which segment numbers are involved, what script line they cover, and why you conclude the earlier one is a bad take. Example of a good reason: "Segment [3] (0.00s–4.20s) covers the same script LINE 2 as segment [7] (11.30s–15.80s), which appears later, so [3] is the bad take." Generic reasons like "retake detected" or "duplicate line" are not acceptable.
- After writing the reason, re-read what you wrote and ask yourself: "How certain am I, based only on the evidence I just described?" Use that self-check to assign `confidence` (0.0–1.0).
- Calibration guide: clear, unambiguous retake = 0.90–0.95. Probable retake with minor uncertainty = 0.75–0.89. Ambiguous case = 0.50–0.74. Never assign 0.99 unless the evidence is overwhelming and you have re-read your own reason and confirmed it.

STORY MARKERS: Identify 3-6 key narrative moments (scene changes, emotional peaks, story resolution).

SFX PROPOSALS: Suggest exactly 5 timestamps where sound effects would enhance the story. Be specific (e.g. "door creaking", "birds chirping", "thunder").

SUNO PROMPT: Write a music generation prompt that matches the story's mood, pace, and setting. Include style, instruments, and emotional tone.\
"""

TOOL_DEFINITION = {
    "name": "submit_analysis",
    "description": "Submit the structured post-production analysis for the audio recording.",
    "input_schema": {
        "type": "object",
        "properties": {
            "story_markers": {
                "type": "array",
                "description": "Key narrative moments for Reaper markers",
                "items": {
                    "type": "object",
                    "properties": {
                        "time": {"type": "number"},
                        "label": {"type": "string"},
                        "color": {"type": "string", "enum": ["green", "blue", "purple"]},
                    },
                    "required": ["time", "label", "color"],
                },
            },
            "sfx_proposals": {
                "type": "array",
                "description": "Exactly 5 sound effect placement suggestions",
                "items": {
                    "type": "object",
                    "properties": {
                        "time": {"type": "number"},
                        "description": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["time", "description", "reason"],
                },
            },
            "edits": {
                "type": "array",
                "description": "List of regions to delete (bad takes and silences)",
                "items": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "number"},
                        "end": {"type": "number"},
                        "type": {"type": "string", "enum": ["bad_take", "silence"]},
                        "affected_script_line": {
                            "type": "integer",
                            "description": "1-indexed line number from the reference script that this edit relates to",
                        },
                        "reason": {
                            "type": "string",
                            "description": "MUST be written before confidence — cite specific segment IDs and script line numbers as evidence for this cut",
                        },
                        "confidence": {
                            "type": "number",
                            "description": "0.0-1.0 calibrated after writing reason",
                        },
                    },
                    "required": ["start", "end", "type", "affected_script_line", "reason", "confidence"],
                },
            },
            "suno_prompt": {
                "type": "string",
                "description": "Music generation prompt for Suno based on the story's mood",
            },
        },
        "required": ["story_markers", "sfx_proposals", "edits", "suno_prompt"],
    },
}

MODEL = "claude-opus-4-6"


def load_transcript(transcript_path: Path) -> dict:
    """Load and parse the transcript JSON file."""
    try:
        raw = transcript_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"ERROR: Transcript file not found: {transcript_path}", file=sys.stderr)
        sys.exit(1)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"ERROR: Transcript JSON is malformed: {exc}", file=sys.stderr)
        sys.exit(1)

    # Validate required top-level keys so downstream code never silently operates on
    # a wrong file (e.g. a plain audio-info JSON or an unrelated file).
    for required_key in ("segments",):
        if required_key not in data:
            print(
                f"ERROR: transcript JSON is missing '{required_key}' key — "
                "was it produced by 01_transcribe.py?",
                file=sys.stderr,
            )
            sys.exit(1)

    if not isinstance(data["segments"], list):
        print(
            "ERROR: transcript JSON 'segments' value is not a list — "
            "was it produced by 01_transcribe.py?",
            file=sys.stderr,
        )
        sys.exit(1)

    return data


def load_script(script_path: Path) -> list[str]:
    """Load the reference script lines from a text file."""
    try:
        text = script_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"ERROR: Script file not found: {script_path}", file=sys.stderr)
        sys.exit(1)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines


def build_compact_transcript(transcript: dict) -> str:
    """
    Build a compact text representation of the transcript for Claude.

    Includes:
      - Segment list with timestamps and text
      - Word-timing index (uncertain words + first/last word of each segment)
    """
    segments = transcript.get("segments", [])
    words_all = transcript.get("words", [])

    # --- Segment block ---
    segment_lines = []
    for seg in segments:
        seg_id = seg["id"]
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()
        segment_lines.append(f'[{seg_id}] {start:.2f}s-{end:.2f}s: "{text}"')

    segment_block = "\n".join(segment_lines)

    # --- Word-timing index ---
    # Collect first word and last TWO words of each segment.
    # The last 2 words are the most likely tight cut boundaries when a bad take is identified:
    # the editor should cut at the final spoken word, not at the segment end timestamp
    # (which may include hundreds of ms of trailing silence before the next take begins).
    boundary_words: set[tuple] = set()

    for seg in segments:
        seg_words = seg.get("words", [])
        if seg_words:
            # First word — useful as a silence-detection start point
            first = seg_words[0]
            boundary_words.add((first["word"], first["start"]))
            # Last two words — tight cut-point anchors for bad-take trimming
            for w in seg_words[-2:]:
                boundary_words.add((w["word"], w["start"]))

    # Build index entries: uncertain words + boundary words
    index_entries = []
    seen = set()

    # Use segment-level words list if top-level words is empty.
    # Build a fresh list to avoid mutating the transcript dict.
    if words_all:
        source_words = words_all
    else:
        source_words = []
        for seg in segments:
            source_words.extend(seg.get("words", []))

    for w in source_words:
        word = w["word"]
        start = w["start"]
        prob = w.get("probability", 1.0)
        key = (word, start)

        if key in seen:
            continue

        is_uncertain = prob < 0.7
        is_boundary = key in boundary_words

        if is_uncertain or is_boundary:
            index_entries.append(f"{word}@{start:.2f}s")
            seen.add(key)

    word_index_block = "  ".join(index_entries) if index_entries else "(none)"

    compact = (
        f"=== TRANSCRIPT SEGMENTS ===\n"
        f"{segment_block}\n\n"
        f"=== WORD-TIMING INDEX (uncertain words + first word and last 2 words of each segment) ===\n"
        f"{word_index_block}"
    )

    return compact


def build_script_block(script_lines: list[str]) -> str:
    """Format script lines for Claude."""
    formatted = []
    for i, line in enumerate(script_lines, start=1):
        formatted.append(f'LINE {i}: "{line}"')
    return "\n".join(formatted)


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for Spanish text."""
    return len(text) // 4


def call_claude(client: anthropic.Anthropic, user_message: str) -> dict:
    """Call Claude with tool_use forced to submit_analysis. Returns the tool input dict."""
    print(f"  Calling {MODEL}...")
    # Estimate tokens from the actual strings sent to the API: system prompt + user message.
    # Using the compact transcript (not raw JSON) is intentional — that is what is sent.
    token_estimate = estimate_tokens(SYSTEM_PROMPT + user_message)
    print(f"  Estimated input tokens: ~{token_estimate:,}")

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=[TOOL_DEFINITION],
            tool_choice={"type": "tool", "name": "submit_analysis"},
            messages=[{"role": "user", "content": user_message}],
        )
    except anthropic.APIError as exc:
        print(f"ERROR: Claude API error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Unexpected error calling Claude API: {exc}", file=sys.stderr)
        sys.exit(1)

    # Extract the tool_use block.
    # Guard against malformed API responses where content blocks may be plain dicts
    # (lacking a .type attribute) instead of SDK objects.
    tool_use_block = None
    content_type_summary = []
    for block in response.content:
        try:
            block_type = block.type
        except AttributeError:
            block_type = block.get("type", "<unknown>") if isinstance(block, dict) else "<unknown>"
        content_type_summary.append(block_type)
        if block_type == "tool_use" and tool_use_block is None:
            tool_use_block = block

    if tool_use_block is None:
        print(
            "ERROR: Claude did not return a tool_use block. "
            "Response content types: " + str(content_type_summary),
            file=sys.stderr,
        )
        sys.exit(1)

    # Retrieve the input payload; guard against the API returning a JSON string
    # instead of an already-parsed dict (observed in rare malformed responses).
    try:
        tool_input = tool_use_block.input
    except AttributeError:
        # Fallback for plain-dict block
        tool_input = tool_use_block.get("input", {}) if isinstance(tool_use_block, dict) else {}

    if isinstance(tool_input, str):
        try:
            tool_input = json.loads(tool_input)
        except json.JSONDecodeError as exc:
            print(
                f"ERROR: tool_use block 'input' is a string and could not be parsed as JSON: {exc}",
                file=sys.stderr,
            )
            sys.exit(1)

    if not isinstance(tool_input, dict):
        print(
            f"ERROR: tool_use block 'input' has unexpected type {type(tool_input).__name__!r}; "
            "expected a dict.",
            file=sys.stderr,
        )
        sys.exit(1)

    return tool_input


def derive_output_path(transcript_path: Path) -> Path:
    """
    Derive the output analysis path from the transcript path.
    story_transcript.json -> story_analysis.json
    """
    stem = transcript_path.stem  # e.g. "story_transcript"
    if stem.endswith("_transcript"):
        base = stem[: -len("_transcript")]
    else:
        base = stem
    return transcript_path.parent / f"{base}_analysis.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: Analyze transcript vs. script using Claude API.",
    )
    parser.add_argument(
        "transcript_path",
        type=Path,
        help="Path to <basename>_transcript.json produced by Stage 1.",
    )
    parser.add_argument(
        "script_path",
        type=Path,
        help="Path to <basename>_script.txt produced by Stage 1.",
    )
    args = parser.parse_args()

    transcript_path: Path = args.transcript_path.resolve()
    script_path: Path = args.script_path.resolve()

    # --- Check API key ---
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "ERROR: ANTHROPIC_API_KEY environment variable is not set. "
            "Export it before running this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Load inputs ---
    print(f"[1/4] Loading transcript: {transcript_path}")
    transcript = load_transcript(transcript_path)
    audio_file = transcript.get("audio_file", "unknown")
    duration = transcript.get("duration_seconds", 0.0)
    n_segments = len(transcript.get("segments", []))
    print(f"      Audio: {audio_file} | Duration: {duration:.1f}s | Segments: {n_segments}")

    print(f"[2/4] Loading script: {script_path}")
    script_lines = load_script(script_path)
    print(f"      Script lines: {len(script_lines)}")
    if not script_lines:
        print(
            f"WARNING: Script file {script_path} is empty — "
            "Claude will analyse from the transcript alone (no retake detection possible).",
            file=sys.stderr,
        )

    # --- Build compact representation ---
    compact_transcript = build_compact_transcript(transcript)
    script_block = build_script_block(script_lines)

    user_message = (
        "=== REFERENCE SCRIPT ===\n"
        f"{script_block}\n\n"
        f"{compact_transcript}\n\n"
        "Please analyze the recording against the reference script and call submit_analysis "
        "with your findings."
    )

    # --- Call Claude ---
    print(f"[3/4] Calling Claude API (model: {MODEL})...")
    client = anthropic.Anthropic(api_key=api_key)
    analysis: dict = call_claude(client, user_message)

    # --- Write output ---
    output_path = derive_output_path(transcript_path)
    print(f"[4/4] Writing analysis: {output_path}")
    try:
        output_path.write_text(
            json.dumps(analysis, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except (PermissionError, OSError) as exc:
        print(f"ERROR: Could not write output file {output_path}: {exc}", file=sys.stderr)
        sys.exit(1)

    # --- Summary ---
    n_edits = len(analysis.get("edits", []))
    n_markers = len(analysis.get("story_markers", []))
    n_sfx = len(analysis.get("sfx_proposals", []))
    bad_takes = sum(1 for e in analysis.get("edits", []) if e.get("type") == "bad_take")
    silences = sum(1 for e in analysis.get("edits", []) if e.get("type") == "silence")

    print()
    print("=== Analysis Summary ===")
    print(f"  Edits proposed : {n_edits}  (bad takes: {bad_takes}, silences: {silences})")
    print(f"  Story markers  : {n_markers}")
    print(f"  SFX proposals  : {n_sfx}")
    print(f"  Output written : {output_path}")


if __name__ == "__main__":
    main()
