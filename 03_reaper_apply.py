"""
Stage 3: Apply analysis edits inside REAPER DAW via reapy.

Reads the analysis JSON produced by Stage 2 and applies all edits inside
REAPER using the reapy library (Python bindings for REAPER's ReaScript API).

Usage:
    python 03_reaper_apply.py <audio_path> <analysis_path>
"""

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import reapy
except ImportError:
    print(
        "ERROR: reapy-boost is not installed. Run: pip install reapy-boost",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Pipeline constants
# ---------------------------------------------------------------------------

# Confidence thresholds for edit classification
CONFIDENCE_AUTO: float = 0.85    # >= this → auto-apply cut silently
CONFIDENCE_REVIEW: float = 0.60  # >= this (and < AUTO) → cut + REVIEW marker

# Dialogue Spacer parameters
GAP_S: float = 0.500    # seconds of silence between clips
FADE_S: float = 0.100   # seconds for fade-in / fade-out


def reaper_color(r: int, g: int, b: int) -> int:
    """
    Convert an RGB triplet to the packed integer REAPER expects for marker/item colors.

    Uses ColorToNative so the byte order is correct on every platform, then sets
    bit 24 (0x1000000) which REAPER requires to treat the value as a custom color
    rather than falling back to the default theme color.
    """
    return reapy.reascript_api.ColorToNative(r, g, b) | 0x1000000


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3: Apply voice-over analysis edits inside REAPER."
    )
    parser.add_argument(
        "audio_path",
        type=Path,
        help="Source audio file (WAV/MP3/etc).",
    )
    parser.add_argument(
        "analysis_path",
        type=Path,
        help="Analysis JSON produced by Stage 2 (<basename>_analysis.json).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_inputs(audio_path: Path, analysis_path: Path) -> dict:
    """Validate file existence and JSON structure. Returns the parsed analysis dict."""
    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    if not analysis_path.exists():
        print(f"ERROR: Analysis file not found: {analysis_path}", file=sys.stderr)
        sys.exit(1)

    try:
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: Could not parse analysis JSON: {exc}", file=sys.stderr)
        sys.exit(1)

    required_keys = {"story_markers", "sfx_proposals", "edits", "suno_prompt"}
    missing = required_keys - set(analysis.keys())
    if missing:
        print(
            f"ERROR: Analysis JSON is missing required keys: {sorted(missing)}",
            file=sys.stderr,
        )
        sys.exit(1)

    return analysis


# ---------------------------------------------------------------------------
# REAPER helpers
# ---------------------------------------------------------------------------

def find_or_create_vo_track(project) -> object:
    """Return the track named 'VO', creating it at index 0 if absent."""
    for track in project.tracks:
        if track.name == "VO":
            return track
    return project.add_track(index=0, name="VO")


def calculate_insert_position(vo_track) -> float:
    """
    Return the absolute timeline position (seconds) where the new audio is inserted.

    Always leaves at least 2 minutes of headroom for intro music — never inserts at 0:00.
    """
    items = vo_track.items
    if items:
        return max(item.position + item.length for item in items) + 120.0
    return 120.0


def insert_audio(project, vo_track, audio_path: Path, insert_pos: float) -> tuple:
    """
    Insert audio_path onto vo_track at insert_pos.

    Returns (raw_item, time_offset).
    time_offset is raw_item.position — the actual insert position, which may
    differ from insert_pos by a tiny float and is used as the origin for all
    timestamp arithmetic in subsequent steps.
    """
    project.cursor_position = insert_pos

    # Deselect all tracks, then select only the VO track
    for track in project.tracks:
        track.unselect()
    vo_track.select()

    result = reapy.reascript_api.InsertMedia(audio_path.resolve().as_posix(), 0)
    if result == 0:
        print(
            f"ERROR: InsertMedia returned 0 — REAPER could not find or decode: {audio_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Retry up to 3 times: reapy's item cache may be stale immediately after insert.
    raw_item = None
    for attempt in range(3):
        project.make_current_project()
        items = vo_track.items
        if items:
            raw_item = items[-1]
            break
        time.sleep(0.1)

    if raw_item is None:
        print(
            "ERROR: InsertMedia succeeded but no item appeared on the VO track "
            "after 3 attempts. Cannot determine time_offset.",
            file=sys.stderr,
        )
        sys.exit(1)

    time_offset = raw_item.position
    return raw_item, time_offset


def find_item_containing(vo_track, abs_pos: float, cached_items=None):
    """
    Return the media item on vo_track whose range [position, position+length) contains abs_pos.
    Returns None if no such item exists.

    Pass *cached_items* to avoid an IPC round-trip to REAPER when the caller
    already holds a fresh snapshot of vo_track.items.
    """
    items = cached_items if cached_items is not None else vo_track.items
    for item in items:
        if item.position <= abs_pos < item.position + item.length:
            return item
    return None


def split_at(project, vo_track, item, split_pos: float):
    """
    Split *item* at split_pos using REAPER action 40757.

    Deselects ALL items first via action 40289 (so stray selections on other
    tracks cannot cause unintended splits), selects only this item, moves the
    project cursor, fires the action, then re-queries vo_track.items to find
    the two resulting pieces by position comparison with a 1 ms tolerance
    (required because REAPER float arithmetic is imprecise).

    Returns (left_item, right_item).
      left_item  — the piece whose END is at split_pos  (i.position + i.length ≈ split_pos)
      right_item — the piece whose START is at split_pos (i.position ≈ split_pos)
    """
    TOL = 0.001  # seconds — generous enough for REAPER float rounding

    # Deselect every item in the project, then select only the target.
    project.perform_action(40289)  # Item: Unselect all items
    item.select()

    project.cursor_position = split_pos
    project.perform_action(40757)  # Item: Split items at edit cursor

    # Re-query — the original item reference is stale after the split.
    all_items = sorted(vo_track.items, key=lambda i: i.position)

    # Left piece: its END (position + length) equals split_pos.
    left_candidates = [i for i in all_items if abs(i.position + i.length - split_pos) < TOL]
    left_item = max(left_candidates, key=lambda i: i.position) if left_candidates else None

    # Right piece: its START equals split_pos.
    right_candidates = [i for i in all_items if abs(i.position - split_pos) < TOL]
    right_item = min(right_candidates, key=lambda i: i.position) if right_candidates else None

    return left_item, right_item


# ---------------------------------------------------------------------------
# Step 5: Apply edits
# ---------------------------------------------------------------------------

def apply_edits(project, vo_track, analysis: dict, time_offset: float) -> list:
    """
    Apply edits from analysis to vo_track according to confidence thresholds.

    Returns a list of pending marker dicts to be placed in Step 7:
        [{"position": float, "label": str, "color": int}, ...]

    Confidence rules (see module-level constants):
        >= CONFIDENCE_AUTO   → cut silently (auto-apply)
        CONFIDENCE_REVIEW–AUTO → cut + yellow REVIEW marker
        < CONFIDENCE_REVIEW  → skip cut, red SKIPPED marker

    Edits are processed from end → start (descending) so earlier splits
    do not shift later timestamps.  Ripple editing is intentionally skipped;
    the Dialogue Spacer (Step 6) re-positions all items sequentially.
    """
    pending_markers: list = []

    raw_edits = analysis.get("edits") or []  # treat null/missing as empty list
    if not isinstance(raw_edits, list):
        print(
            f"WARNING: 'edits' field is not a list (got {type(raw_edits).__name__}). "
            "Treating as empty.",
            file=sys.stderr,
        )
        raw_edits = []

    # Validate each edit and drop malformed entries before any processing.
    edits = []
    for idx, edit in enumerate(raw_edits):
        if not isinstance(edit, dict):
            print(
                f"WARNING: edit[{idx}] is not a dict — skipping.",
                file=sys.stderr,
            )
            continue
        missing_fields = [f for f in ("start", "end") if f not in edit]
        if missing_fields:
            print(
                f"WARNING: edit[{idx}] is missing required fields {missing_fields} — skipping.",
                file=sys.stderr,
            )
            continue
        edits.append(edit)

    # Partition edits by confidence
    auto_cuts = []    # confidence >= CONFIDENCE_AUTO
    review_cuts = []  # CONFIDENCE_REVIEW <= confidence < CONFIDENCE_AUTO
    skipped = []      # confidence < CONFIDENCE_REVIEW

    for edit in edits:
        conf = edit.get("confidence", 0.0)
        if conf >= CONFIDENCE_AUTO:
            auto_cuts.append(edit)
        elif conf >= CONFIDENCE_REVIEW:
            review_cuts.append(edit)
        else:
            skipped.append(edit)

    # ------------------------------------------------------------------
    # Overlap detection: merge any overlapping cuttable edits so that the
    # descending-order processing loop never encounters a partially-cut range.
    # Run in a loop because merging two edits can create a new overlap with a
    # third.
    # ------------------------------------------------------------------
    def _merge_overlapping(edit_list: list) -> list:
        """Return a new list with overlapping edits merged into their union range."""
        if not edit_list:
            return edit_list
        # Sort by start time ascending for easy pairwise comparison.
        sorted_edits = sorted(edit_list, key=lambda e: e["start"])
        merged = [sorted_edits[0].copy()]
        for current in sorted_edits[1:]:
            prev = merged[-1]
            if current["start"] < prev["end"]:  # overlap
                print(
                    f"WARNING: overlapping edits detected — "
                    f"[{prev['start']:.3f}s–{prev['end']:.3f}s] overlaps "
                    f"[{current['start']:.3f}s–{current['end']:.3f}s]. "
                    "Merging into union range.",
                    file=sys.stderr,
                )
                prev["end"] = max(prev["end"], current["end"])
                # Keep the higher confidence of the two merged edits.
                prev["confidence"] = max(
                    prev.get("confidence", 0.0), current.get("confidence", 0.0)
                )
            else:
                merged.append(current.copy())
        return merged

    auto_cuts = _merge_overlapping(auto_cuts)
    review_cuts = _merge_overlapping(review_cuts)
    # Also check across the combined cuttable set so that an auto_cut and a
    # review_cut whose ranges overlap are caught.
    combined = _merge_overlapping(
        sorted(auto_cuts + review_cuts, key=lambda e: e["start"])
    )
    # Re-split back into auto / review by the (possibly updated) confidence.
    auto_cuts = [e for e in combined if e.get("confidence", 0.0) >= CONFIDENCE_AUTO]
    review_cuts = [e for e in combined if CONFIDENCE_REVIEW <= e.get("confidence", 0.0) < CONFIDENCE_AUTO]

    # Collect SKIPPED markers (no cuts)
    for edit in skipped:
        abs_start = edit["start"] + time_offset
        label = f"SKIPPED: {edit.get('reason', '')[:60]}"
        pending_markers.append({"position": abs_start, "label": label, "color": reaper_color(255, 0, 0)})
        print(
            f"  SKIPPED [{edit.get('type', '?')}] {edit['start']:.3f}s–{edit['end']:.3f}s "
            f"(confidence={edit.get('confidence', 0.0):.2f})"
        )

    # Collect REVIEW markers for medium-confidence cuts
    for edit in review_cuts:
        abs_start = edit["start"] + time_offset
        label = f"REVIEW: {edit.get('reason', '')[:60]}"
        pending_markers.append({"position": abs_start, "label": label, "color": reaper_color(255, 255, 0)})

    # All cuts (auto + review), processed end → start
    cuttable = sorted(auto_cuts + review_cuts, key=lambda e: e["start"], reverse=True)
    edits_applied = 0

    for edit in cuttable:
        conf = edit.get("confidence", 0.0)
        abs_start = edit["start"] + time_offset
        abs_end = edit["end"] + time_offset

        # 1. Find the item that contains abs_start
        container = find_item_containing(vo_track, abs_start)
        if container is None:
            print(
                f"  WARNING: edit index out of bounds — no item contains "
                f"abs_start={abs_start:.4f}s "
                f"(edit {edit['start']:.3f}s–{edit['end']:.3f}s). Skipping.",
                file=sys.stderr,
            )
            pending_markers.append({
                "position": abs_start,
                "label": f"SKIPPED (out of bounds): {edit['start']:.3f}s–{edit['end']:.3f}s",
                "color": reaper_color(255, 0, 0),
            })
            continue

        # 2. Split at abs_start → left and right parts
        _left, right_item = split_at(project, vo_track, container, abs_start)
        if right_item is None:
            print(
                f"  WARNING: Split at {abs_start:.4f}s produced no right item. Skipping.",
                file=sys.stderr,
            )
            continue

        # 3. Split the right item at abs_end → bad_region and remainder
        # Clamp abs_end to stay inside right_item
        right_end = right_item.position + right_item.length
        effective_end = min(abs_end, right_end - 1e-6)

        bad_region, _remainder = split_at(project, vo_track, right_item, effective_end)
        if bad_region is None:
            # Fallback: the item that starts at abs_start is the bad region
            bad_region = find_item_containing(vo_track, abs_start)
        if bad_region is None:
            print(
                f"  WARNING: Could not isolate bad region "
                f"[{abs_start:.4f}s–{effective_end:.4f}s]. Skipping delete.",
                file=sys.stderr,
            )
            continue

        # 4. Delete the bad region
        bad_region.delete()
        edits_applied += 1

        print(
            f"  CUT [{edit.get('type', '?')}] "
            f"{edit['start']:.3f}s–{edit['end']:.3f}s "
            f"(confidence={conf:.2f})"
        )

    return pending_markers, edits_applied


# ---------------------------------------------------------------------------
# Step 6: Dialogue Spacer
# ---------------------------------------------------------------------------

def apply_dialogue_spacer(vo_track) -> None:
    """
    Re-implementation of DialogueSpacer.py (no UI).

    Sorts all items on vo_track by position ascending and places them
    sequentially with exactly GAP seconds between consecutive clips,
    anchored to where the first item already sits on the timeline.

    Using absolute positions (not additive offsets) is critical: after
    edits, gaps between items are irregular, so accumulating offsets on top
    of existing positions would compound those irregularities instead of
    normalising them.

    Also applies FADE_S linear fade-in and fade-out to every clip.
    No clip extension — exact edit boundaries are preserved.
    """
    items = sorted(vo_track.items, key=lambda i: i.position)
    if not items:
        return

    # Anchor the cursor to where the first item already sits so the overall
    # block does not move on the timeline.
    cursor = items[0].position

    for item in items:
        item.position = cursor
        cursor += item.length + GAP_S

        item.set_info_value("D_FADEINLEN",   FADE_S)
        item.set_info_value("D_FADEOUTLEN",  FADE_S)
        item.set_info_value("C_FADEINSHAPE",  0)   # 0 = linear (explicit, ignores project default)
        item.set_info_value("C_FADEOUTSHAPE", 0)   # 0 = linear


# ---------------------------------------------------------------------------
# Step 7: Place markers
# ---------------------------------------------------------------------------

def place_markers(
    project,
    analysis: dict,
    time_offset: float,
    pending_markers: list,
) -> None:
    """
    Place story markers, SFX markers, and any pending REVIEW/SKIPPED markers
    collected during the edit phase.
    """
    color_map = {
        "green":  reaper_color(0,   255,   0),
        "blue":   reaper_color(0,     0, 255),
        "purple": reaper_color(153,  50, 204),
    }

    # Story markers
    for marker in analysis.get("story_markers", []):
        position = marker["time"] + time_offset
        color = color_map.get(marker.get("color", "green"), reaper_color(0, 255, 0))
        project.add_marker(position=position, name=marker["label"], color=color)
        print(f"  Story marker '{marker['label']}' at {position:.3f}s")

    # SFX proposals
    for sfx in analysis.get("sfx_proposals", []):
        position = sfx["time"] + time_offset
        name = f"SFX: {sfx['description']}"
        project.add_marker(position=position, name=name, color=reaper_color(255, 140, 0))
        print(f"  SFX marker '{name}' at {position:.3f}s")

    # REVIEW and SKIPPED markers collected during Step 5
    for m in pending_markers:
        project.add_marker(position=m["position"], name=m["label"], color=m["color"])
        print(f"  Marker '{m['label']}' at {m['position']:.3f}s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    audio_path: Path = args.audio_path.resolve()
    analysis_path: Path = args.analysis_path.resolve()

    # Validate inputs before touching REAPER
    analysis = validate_inputs(audio_path, analysis_path)

    # ------------------------------------------------------------------
    # Step 1: Connect to REAPER
    # ------------------------------------------------------------------
    try:
        reapy.connect()
        print("Connected to REAPER.")
    except Exception:
        print(
            "ERROR: Could not connect to REAPER. Make sure REAPER is running "
            "and the reapy server is enabled "
            "(Extensions > reapy server > activate).",
            file=sys.stderr,
        )
        sys.exit(1)

    edits_applied = 0  # tracked here so the except block can always log it
    project = None     # guard so the finally block can safely test for it
    try:
        project = reapy.Project()

        # ------------------------------------------------------------------
        # Step 2–9: All destructive REAPER operations inside a single undo
        # block so the user can revert everything with one Ctrl-Z.
        # end_undo_block is called in the finally clause so it always closes,
        # even when an exception is raised mid-pipeline.
        # ------------------------------------------------------------------
        project.begin_undo_block()

        # ------------------------------------------------------------------
        # Step 2: Find or create the "VO" track
        # ------------------------------------------------------------------
        vo_track = find_or_create_vo_track(project)
        print(f"VO track ready ('{vo_track.name}').")

        # ------------------------------------------------------------------
        # Step 3: Calculate insert position
        # ------------------------------------------------------------------
        insert_pos = calculate_insert_position(vo_track)
        print(f"Insert position: {insert_pos:.4f}s")

        # ------------------------------------------------------------------
        # Step 4: Insert the audio file onto the VO track
        # ------------------------------------------------------------------
        _raw_item, time_offset = insert_audio(
            project, vo_track, audio_path, insert_pos
        )
        print(
            f"Audio inserted: '{audio_path.name}' "
            f"(time_offset={time_offset:.4f}s)."
        )

        # ------------------------------------------------------------------
        # Step 5: Apply edits with confidence thresholds
        # ------------------------------------------------------------------
        print("Applying edits...")
        pending_markers, edits_applied = apply_edits(project, vo_track, analysis, time_offset)
        print(f"  {edits_applied} edit(s) applied.")

        # ------------------------------------------------------------------
        # Step 6: Dialogue Spacer
        # ------------------------------------------------------------------
        print("Running Dialogue Spacer...")
        apply_dialogue_spacer(vo_track)

        # ------------------------------------------------------------------
        # Step 7: Place story markers, SFX markers, REVIEW/SKIPPED markers
        # ------------------------------------------------------------------
        print("Placing markers...")
        place_markers(project, analysis, time_offset, pending_markers)

        # ------------------------------------------------------------------
        # Step 8: Print the suno_prompt — written to stdout.buffer with
        # explicit UTF-8 so Windows CP1252 consoles don't raise
        # UnicodeEncodeError on em-dashes, accented characters, etc.
        # ------------------------------------------------------------------
        suno_header = "\n--- SUNO PROMPT ---\n"
        suno_footer = "\n-------------------\n"
        suno_text = analysis["suno_prompt"] or ""
        sys.stdout.buffer.write(
            (suno_header + suno_text + suno_footer).encode("utf-8", errors="replace")
        )
        sys.stdout.buffer.flush()

        # ------------------------------------------------------------------
        # Step 9: Save project
        # ------------------------------------------------------------------
        project.perform_action(40026)  # File: Save project
        print("Stage 3 complete.")

    except Exception as exc:
        print(
            f"ERROR during REAPER operations: {exc} "
            f"({edits_applied} edit(s) had been applied before this failure).",
            file=sys.stderr,
        )
        sys.exit(1)
    finally:
        # Always close the undo block (no-op if begin_undo_block was never
        # reached) and always disconnect from REAPER.
        if project is not None:
            try:
                project.end_undo_block("VO Auto-Edit Pipeline")
            except Exception:
                pass
        try:
            reapy.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
