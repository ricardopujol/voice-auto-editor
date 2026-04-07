"""
Stage 3: Apply analysis edits inside REAPER via Lua ReaScript + HTTP web interface.

Generates a Lua ReaScript from the analysis JSON, writes it to REAPER's Scripts
folder, updates reaper.ini so it is the "last ReaScript", then triggers it via
REAPER's built-in HTTP web interface (action 40605 = ReaScript: Run last ReaScript).

REAPER web interface setup (one-time):
  REAPER → Preferences → Control/OSC/Web → Web browser interface
  Check "Enable", set port to 8080, click OK.

Usage:
    python 03_reaper_apply.py <audio_path> <analysis_path>
"""

import json
import os
import sys
import tempfile
from pathlib import Path

from colorama import Fore, Style, init as colorama_init
from datetime import datetime

colorama_init(autoreset=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REAPER_SCRIPTS_DIR = Path(os.environ["APPDATA"]) / "REAPER" / "Scripts"
REAPER_INI = Path(os.environ["APPDATA"]) / "REAPER" / "reaper.ini"
LUA_SCRIPT_NAME  = "vo_auto_edit.lua"
TRIGGER_FILE     = REAPER_SCRIPTS_DIR / "vo_trigger.txt"
CONFIDENCE_AUTO = 0.85
CONFIDENCE_REVIEW = 0.60
GAP_S = 0.500
FADE_S = 0.100


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(emoji: str, color: str, msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"{Style.DIM}{ts}{Style.RESET_ALL} {color}{emoji}  {msg}{Style.RESET_ALL}")


def err(msg: str) -> None:
    print(f"{Fore.RED}✖  {msg}{Style.RESET_ALL}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_inputs(audio_path: Path, analysis_path: Path) -> dict:
    if not audio_path.exists():
        err(f"Audio file not found: {audio_path}")
        sys.exit(1)
    if not analysis_path.exists():
        err(f"Analysis file not found: {analysis_path}")
        sys.exit(1)
    try:
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        err(f"Could not parse analysis JSON: {exc}")
        sys.exit(1)
    # edits is the only truly required key — without it there's nothing to do
    if "edits" not in analysis:
        err("Analysis JSON is missing 'edits' key — was it produced by 02_analyze.py?")
        sys.exit(1)
    # optional keys: fill in safe defaults if Claude was cut off mid-response
    analysis.setdefault("story_markers", [])
    analysis.setdefault("sfx_proposals", [])
    analysis.setdefault("suno_prompt", "")
    if not analysis["story_markers"] and not analysis["sfx_proposals"]:
        print("WARNING: story_markers and sfx_proposals are empty — Claude response may have been truncated. Increase max_tokens in 02_analyze.py.", file=sys.stderr)
    return analysis


# ---------------------------------------------------------------------------
# Lua script generation
# ---------------------------------------------------------------------------

def _lua_str(s: str) -> str:
    """Escape a Python string for safe embedding as a Lua string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _lua_num(n: float) -> str:
    return f"{n:.6f}"


def build_lua_script(audio_path: Path, analysis: dict) -> str:
    audio_posix = audio_path.as_posix()

    # --- process edits ---
    raw_edits = analysis.get("edits") or []
    if not isinstance(raw_edits, list):
        raw_edits = []

    valid_edits = []
    for idx, edit in enumerate(raw_edits):
        if not isinstance(edit, dict):
            continue
        if "start" not in edit or "end" not in edit:
            continue
        valid_edits.append(edit)

    def merge_overlapping(edit_list):
        if not edit_list:
            return []
        srt = sorted(edit_list, key=lambda e: e["start"])
        merged = [srt[0].copy()]
        for cur in srt[1:]:
            prev = merged[-1]
            if cur["start"] < prev["end"]:
                prev["end"] = max(prev["end"], cur["end"])
                prev["confidence"] = max(
                    prev.get("confidence", 0.0), cur.get("confidence", 0.0)
                )
            else:
                merged.append(cur.copy())
        return merged

    auto_cuts = [e for e in valid_edits if e.get("confidence", 0.0) >= CONFIDENCE_AUTO]
    review_cuts = [e for e in valid_edits if CONFIDENCE_REVIEW <= e.get("confidence", 0.0) < CONFIDENCE_AUTO]
    skipped = [e for e in valid_edits if e.get("confidence", 0.0) < CONFIDENCE_REVIEW]

    combined = merge_overlapping(sorted(auto_cuts + review_cuts, key=lambda e: e["start"]))
    auto_cuts = [e for e in combined if e.get("confidence", 0.0) >= CONFIDENCE_AUTO]
    review_cuts = [e for e in combined if CONFIDENCE_REVIEW <= e.get("confidence", 0.0) < CONFIDENCE_AUTO]

    # all cuttable edits sorted descending (process end→start to avoid index shift)
    cuttable = sorted(auto_cuts + review_cuts, key=lambda e: e["start"], reverse=True)
    # ascending copy used by remap_time (cuttable itself is descending)
    cuts_asc = sorted(auto_cuts + review_cuts, key=lambda e: e["start"])

    def remap_time(t: float, cuts: list) -> float:
        """
        Convert an original audio timestamp to its final REAPER timeline position
        after cuts are applied and the spacer adds gaps between clips.

        Algorithm:
        1. Subtract the total duration of all cuts that occur before time t
        2. Add spacer gaps: each completed cut before t adds one GAP_S

        Gap count reasoning:
          The spacer starts cursor at items[1].position (no gap before item 1).
          After N total cuts, there are N+1 clips with N gaps between them.
          A marker after all N cuts has cuts_before == N, so we add N * GAP_S.
          A marker inside surviving clip K (0-indexed) has cuts_before == K
          (K cuts completed before reaching this clip), so we add K * GAP_S.
          In both cases cuts_before == number of gaps the spacer inserted before
          the marker's position, which is exactly correct.
        """
        removed = 0.0
        for cut in cuts:
            cut_start = cut["start"]
            cut_end = cut["end"]
            if cut_end <= t:
                removed += cut_end - cut_start
            elif cut_start < t:
                removed += t - cut_start
        adjusted = t - removed
        cuts_before = sum(1 for c in cuts if c["end"] <= t)
        adjusted += cuts_before * GAP_S
        return adjusted

    def snap_to_cut_boundary(t: float, label: str, cuts: list) -> float:
        """
        If t falls inside a cut region, warn and snap it to the cut's start
        (the last surviving moment before the cut).  Returns the (possibly
        adjusted) time to pass into remap_time().
        """
        for cut in cuts:
            if cut["start"] < t < cut["end"]:
                print(
                    f"WARNING: story marker '{label}' at {t:.2f}s falls inside a "
                    f"cut region ({cut['start']:.2f}s–{cut['end']:.2f}s) — "
                    f"it will be placed at the cut boundary instead.",
                    file=sys.stderr,
                )
                return cut["start"]
        return t

    # story markers
    story_markers = analysis.get("story_markers") or []
    sfx_proposals = analysis.get("sfx_proposals") or []

    lines = []
    w = lines.append

    w("-- VO Auto-Edit Pipeline — generated by 03_reaper_apply.py")
    w("-- Do not edit manually; regenerate by re-running the pipeline.")
    w("")
    w("reaper.Undo_BeginBlock()")
    w("")

    # --- find or create VO track ---
    w("-- Find or create VO track (case-insensitive, whitespace-trimmed name match)")
    w("local vo_track = nil")
    w("for i = 0, reaper.CountTracks(0) - 1 do")
    w("  local track = reaper.GetTrack(0, i)")
    w("  local _, name = reaper.GetTrackName(track)")
    w("  if name:lower():gsub('^%s+', ''):gsub('%s+$', '') == 'vo' then vo_track = track; break end")
    w("end")
    w("if not vo_track then")
    w("  reaper.InsertTrackAtIndex(reaper.CountTracks(0), true)")
    w("  vo_track = reaper.GetTrack(0, reaper.CountTracks(0) - 1)")
    w("  reaper.GetSetMediaTrackInfo_String(vo_track, 'P_NAME', 'VO', true)")
    w("end")
    w("")

    # --- calculate insert position ---
    w("-- Calculate insert position (120s after last item end, min 120s)")
    w("local last_end = 0")
    w("for i = 0, reaper.CountTrackMediaItems(vo_track) - 1 do")
    w("  local item = reaper.GetTrackMediaItem(vo_track, i)")
    w("  local pos = reaper.GetMediaItemInfo_Value(item, 'D_POSITION')")
    w("  local len = reaper.GetMediaItemInfo_Value(item, 'D_LENGTH')")
    w("  if pos + len > last_end then last_end = pos + len end")
    w("end")
    w("local insert_pos = last_end > 0 and (last_end + 120.0) or 120.0")
    w("")

    # --- deselect all, select VO, insert media ---
    w("-- Deselect all tracks, select VO, insert audio")
    w("for i = 0, reaper.CountTracks(0) - 1 do")
    w("  reaper.SetTrackSelected(reaper.GetTrack(0, i), false)")
    w("end")
    w("reaper.SetOnlyTrackSelected(vo_track)")
    w("reaper.Main_OnCommand(40914, 0)  -- Track: Set first selected track as last touched track")
    w("reaper.SetEditCurPos(insert_pos, false, false)")
    w(f"reaper.InsertMedia({_lua_str(audio_posix)}, 0)")
    w("")

    # --- get time_offset + post-insert position verification ---
    w("-- Get actual insert position (time_offset) from the new item")
    w("local item_count = reaper.CountTrackMediaItems(vo_track)")
    w("local new_item = reaper.GetTrackMediaItem(vo_track, item_count - 1)")
    w("local actual_pos = reaper.GetMediaItemInfo_Value(new_item, 'D_POSITION')")
    w("if math.abs(actual_pos - insert_pos) > 1.0 then")
    w("  reaper.SetMediaItemInfo_Value(new_item, 'D_POSITION', insert_pos)")
    w("end")
    w("local time_offset = reaper.GetMediaItemInfo_Value(new_item, 'D_POSITION')")
    w("")

    # --- cuts ---
    if cuttable:
        w("-- Apply cuts (descending order to avoid timestamp shift)")
        for edit in cuttable:
            start = edit["start"]
            end = edit["end"]
            conf = edit.get("confidence", 0.0)
            label = edit.get("type", "cut")
            w(f"do -- {label}: start={start:.3f}, end={end:.3f}, conf={conf:.2f}")
            w(f"  local abs_start = {_lua_num(start)} + time_offset")
            w(f"  local abs_end   = {_lua_num(end)} + time_offset")
            w("  local target_item = nil")
            w("  for i = 0, reaper.CountTrackMediaItems(vo_track) - 1 do")
            w("    local it = reaper.GetTrackMediaItem(vo_track, i)")
            w("    local p = reaper.GetMediaItemInfo_Value(it, 'D_POSITION')")
            w("    local l = reaper.GetMediaItemInfo_Value(it, 'D_LENGTH')")
            w("    if p <= abs_start and abs_start < p + l then target_item = it; break end")
            w("  end")
            w("  if target_item then")
            w("    reaper.SelectAllMediaItems(0, false)")
            w("    reaper.SetMediaItemSelected(target_item, true)")
            w("    reaper.SetEditCurPos(abs_start, false, false)")
            w("    reaper.Main_OnCommand(40757, 0) -- split at cursor")
            w("    local right_item = nil")
            w("    for i = 0, reaper.CountTrackMediaItems(vo_track) - 1 do")
            w("      local it = reaper.GetTrackMediaItem(vo_track, i)")
            w("      local p = reaper.GetMediaItemInfo_Value(it, 'D_POSITION')")
            w("      if math.abs(p - abs_start) < 0.001 then right_item = it; break end")
            w("    end")
            w("    if right_item then")
            w("      reaper.SelectAllMediaItems(0, false)")
            w("      reaper.SetMediaItemSelected(right_item, true)")
            w("      reaper.SetEditCurPos(abs_end, false, false)")
            w("      reaper.Main_OnCommand(40757, 0) -- split at abs_end")
            w("      local bad_item = nil")
            w("      for i = 0, reaper.CountTrackMediaItems(vo_track) - 1 do")
            w("        local it = reaper.GetTrackMediaItem(vo_track, i)")
            w("        local p = reaper.GetMediaItemInfo_Value(it, 'D_POSITION')")
            w("        if math.abs(p - abs_start) < 0.001 then bad_item = it; break end")
            w("      end")
            w("      if bad_item then reaper.DeleteTrackMediaItem(vo_track, bad_item) end")
            w("    end")
            w("  end")
            w("end")
            w("")

    # --- review markers ---
    if review_cuts:
        w("-- REVIEW markers (medium confidence cuts)")
        for edit in review_cuts:
            label = f"REVIEW: {edit.get('reason', '')[:60]}"
            final_time = remap_time(edit["start"], cuts_asc)
            w(f"reaper.AddProjectMarker2(0, false, {_lua_num(final_time)} + time_offset, 0, {_lua_str(label)}, -1, reaper.ColorToNative(255,255,0)|0x1000000)")
        w("")

    # --- skipped markers ---
    if skipped:
        w("-- SKIPPED markers (low confidence, no cut)")
        for edit in skipped:
            label = f"SKIPPED: {edit.get('reason', '')[:60]}"
            final_time = remap_time(edit["start"], cuts_asc)
            w(f"reaper.AddProjectMarker2(0, false, {_lua_num(final_time)} + time_offset, 0, {_lua_str(label)}, -1, reaper.ColorToNative(255,0,0)|0x1000000)")
        w("")

    # --- story markers ---
    if story_markers:
        w("-- Story markers")
        color_map = {
            "green":  "reaper.ColorToNative(0,255,0)|0x1000000",
            "blue":   "reaper.ColorToNative(0,0,255)|0x1000000",
            "purple": "reaper.ColorToNative(153,50,204)|0x1000000",
        }
        for marker in story_markers:
            t = marker.get("time", 0.0)
            label = marker.get("label", "")
            color_key = marker.get("color", "green")
            color_expr = color_map.get(color_key, "reaper.ColorToNative(0,255,0)|0x1000000")
            t = snap_to_cut_boundary(t, label, cuts_asc)
            final_time = remap_time(t, cuts_asc)
            w(f"reaper.AddProjectMarker2(0, false, {_lua_num(final_time)} + time_offset, 0, {_lua_str(label)}, -1, {color_expr})")
        w("")

    # --- sfx markers ---
    if sfx_proposals:
        w("-- SFX proposal markers")
        for sfx in sfx_proposals:
            t = sfx.get("time", 0.0)
            desc = f"SFX: {sfx.get('description', '')}"
            t = snap_to_cut_boundary(t, desc, cuts_asc)
            final_time = remap_time(t, cuts_asc)
            w(f"reaper.AddProjectMarker2(0, false, {_lua_num(final_time)} + time_offset, 0, {_lua_str(desc)}, -1, reaper.ColorToNative(255,140,0)|0x1000000)")
        w("")

    # --- dialogue spacer ---
    w("-- Dialogue Spacer: sequential placement with gap and fades")
    w("-- Only operate on items from THIS session (position >= time_offset - 0.1)")
    w("-- so that previously placed stories are not scrambled.")
    w("local items = {}")
    w("for i = 0, reaper.CountTrackMediaItems(vo_track) - 1 do")
    w("  local it = reaper.GetTrackMediaItem(vo_track, i)")
    w("  local p = reaper.GetMediaItemInfo_Value(it, 'D_POSITION')")
    w("  if p >= time_offset - 0.1 then")
    w("    items[#items+1] = it")
    w("  end")
    w("end")
    w("table.sort(items, function(a, b)")
    w("  return reaper.GetMediaItemInfo_Value(a, 'D_POSITION') < reaper.GetMediaItemInfo_Value(b, 'D_POSITION')")
    w("end)")
    w("if #items > 0 then")
    w("  local cursor = reaper.GetMediaItemInfo_Value(items[1], 'D_POSITION')")
    w("  for _, item in ipairs(items) do")
    w("    reaper.SetMediaItemInfo_Value(item, 'D_POSITION', cursor)")
    w("    local len = reaper.GetMediaItemInfo_Value(item, 'D_LENGTH')")
    w(f"    reaper.SetMediaItemInfo_Value(item, 'D_FADEINLEN',  {_lua_num(FADE_S)})")
    w(f"    reaper.SetMediaItemInfo_Value(item, 'D_FADEOUTLEN', {_lua_num(FADE_S)})")
    w("    reaper.SetMediaItemInfo_Value(item, 'C_FADEINSHAPE',  0)")
    w("    reaper.SetMediaItemInfo_Value(item, 'C_FADEOUTSHAPE', 0)")
    w(f"    cursor = cursor + len + {_lua_num(GAP_S)}")
    w("  end")
    w("end")
    w("")

    # --- finish ---
    w("reaper.Undo_EndBlock('VO Auto-Edit Pipeline', -1)")
    w("reaper.UpdateArrange()")
    w("reaper.TrackList_AdjustWindows(false)")
    w("reaper.Main_SaveProject(0, false)")
    w("reaper.ShowMessageBox('VO Auto-Edit complete!', 'Pipeline', 0)")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Write Lua script
# ---------------------------------------------------------------------------

def write_lua_script(lua: str) -> Path:
    REAPER_SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    script_path = REAPER_SCRIPTS_DIR / LUA_SCRIPT_NAME
    script_path.write_text(lua, encoding="utf-8")
    return script_path


# ---------------------------------------------------------------------------
# Update reaper.ini
# ---------------------------------------------------------------------------

def update_reaper_ini(script_path: Path) -> None:
    """Set lastreascript in reaper.ini [REAPER] section to script_path."""
    if not REAPER_INI.exists():
        err(f"reaper.ini not found at {REAPER_INI}")
        sys.exit(1)

    content = REAPER_INI.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines(keepends=True)

    in_reaper_section = False
    found = False
    new_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            in_reaper_section = stripped.lower() == "[reaper]"
        if in_reaper_section and stripped.lower().startswith("lastreascript="):
            new_lines.append(f"lastreascript={script_path}\n")
            found = True
            continue
        new_lines.append(line)

    if not found:
        # append inside [REAPER] section
        result = []
        in_reaper_section = False
        injected = False
        for line in new_lines:
            result.append(line)
            stripped = line.strip()
            if stripped.lower() == "[reaper]":
                in_reaper_section = True
            elif in_reaper_section and stripped.startswith("[") and not injected:
                result.insert(-1, f"lastreascript={script_path}\n")
                injected = True
        if not injected:
            result.append(f"lastreascript={script_path}\n")
        new_lines = result

    # Write atomically: write to a temp file in the same directory, then
    # rename over the original.  os.replace() is atomic on Windows (NTFS),
    # so REAPER can never read a half-written ini file.
    ini_dir = REAPER_INI.parent
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=ini_dir,
        delete=False,
        suffix=".tmp",
    ) as tmp:
        tmp.write("".join(new_lines))
        tmp_path = tmp.name
    os.replace(tmp_path, REAPER_INI)


# ---------------------------------------------------------------------------
# Web interface
# ---------------------------------------------------------------------------

def write_trigger_file(script_path: Path) -> None:
    """Write the trigger file that vo_listener.lua watches for inside REAPER."""
    TRIGGER_FILE.write_text(str(script_path), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) != 3:
        err("Usage: python 03_reaper_apply.py <audio_path> <analysis_path>")
        sys.exit(1)

    audio_path = Path(sys.argv[1]).resolve()
    analysis_path = Path(sys.argv[2]).resolve()

    log("📂", Fore.CYAN, f"Audio:    {audio_path}")
    log("📂", Fore.CYAN, f"Analysis: {analysis_path}")

    analysis = validate_inputs(audio_path, analysis_path)
    log("✅", Fore.GREEN, "Inputs validated.")

    log("🔨", Fore.YELLOW, "Building Lua script...")
    lua = build_lua_script(audio_path, analysis)

    script_path = write_lua_script(lua)
    log("💾", Fore.GREEN, f"Lua script written: {script_path}")

    write_trigger_file(script_path)
    log("🚀", Fore.GREEN, f"Trigger file written — vo_listener.lua will pick this up in REAPER.")
    log("🎉", Fore.GREEN, "Stage 3 complete.")

    suno = analysis.get("suno_prompt") or ""
    if suno:
        print("\n--- SUNO PROMPT ---")
        sys.stdout.buffer.write(suno.encode("utf-8", errors="replace"))
        sys.stdout.buffer.flush()
        print("\n-------------------\n")


if __name__ == "__main__":
    main()
