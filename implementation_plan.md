# Automated VO Post-Production Pipeline

This document outlines the architecture and execution plan for building your automated Spanish-language VO post-production system.

## Architecture & Data Flow

We will build this modularly, using standalone Python scripts that `n8n` orchestrates using its `Execute Command` nodes (or Python nodes if preferred, but CLI scripts are easier to isolate and test).

1. **Transcription & Script Parsing**: `01_transcribe.py`
   - **Input**: Path to a new audio file and the source PDF script (`AUDIOCUENTOS MINDFULMAMAS...pdf`).
   - **Action**: Extracts text line-by-line from the PDF script. Runs `faster-whisper` (large-v3, Spanish, GPU).
   - **Output**: Generates `<filename>_transcript.json` with word-level timestamps, plus a text file of the parsed script.

2. **AI Analysis (Claude Agent Team)**: `02_analyze.py`
   - **Input**: `<filename>_transcript.json` and the parsed PDF text.
   - **Action**: Constructs a detailed prompt (with hardcoded rules) and calls the Claude API. The prompt will explicitly instruct Claude to comparison-match the spoken transcript against the script rows:
     - Find retakes/stumbles matching the rows, assume the last take is correct, and mark all prior takes of that bit for deletion.
     - Identify silences separating the rows/sentences to mark for cutting.
   - **Output**: Generates `<filename>_analysis.json` conforming to the locked schema below:
     - `story_markers`: Key narrative moments.
     - `sfx_proposals`: 5 SFX spots with reasons.
     - `edits`: List of edit objects, each with:
       - `start`: float (seconds)
       - `end`: float (seconds)
       - `type`: `"bad_take"` | `"silence"`
       - `reason`: short string explanation (e.g. "retake of line 3, narrator restarted mid-sentence") — **must come before `confidence` in the schema**
       - `confidence`: float 0.0–1.0 — how certain Claude is this cut is correct

   **Why `reason` before `confidence` (field ordering is not arbitrary):** LLMs tend to output `0.99` for everything when asked for a confidence score cold. By forcing `reason` to be generated first, Claude must articulate its evidence before grading itself — a lightweight chain-of-thought that results in calibrated, realistic scores. This ordering must be preserved in the system prompt's example schema and in any JSON schema we pass to the API.
     - `suno_prompt`: The requested music prompt.

   **Confidence score behavior in `03_reaper_apply.py`:**
   - `confidence >= 0.85` → apply the cut automatically
   - `0.60 <= confidence < 0.85` → apply the cut but place a yellow Reaper marker at the location flagged "REVIEW"
   - `confidence < 0.60` → skip the cut entirely and place a red marker flagged "SKIPPED - LOW CONFIDENCE"

   This ensures the pipeline never silently destroys audio it wasn't sure about.

3. **Reaper Execution**: `03_reaper_apply.py`
   - **Input**: Path to audio file and `<filename>_analysis.json`.
   - **Action**: Uses the `reapy` API to perform the exact timeline logic you requested:
     - **Import**: Insert the audio into the "VO" track, located exactly 2 minutes after the end of the last existing clip on that track.
     - **Edit**: Apply the edit list (split items and delete bad takes/silences).
     - **Ripple**: Ripple-delete these gaps so the audio flows continuously with 0 gap.
     - **Space & Fade**: Apply the logic from your `DialogueSeparatorAndSilenceAdder` script automatically (no UI prompt) by baking it into this script. This will shift every clip right sequentially by an accumulating **500 ms** and add 100ms fades. **Modification**: As requested, we will *not* extend the clips (we will remove the 100ms `pad_sec` extension applied to both ends found in your original script) after they are cut, preserving the exact edit boundaries.
     - **Markers**: Place colored markers for story beats and SFX proposals.

4. **Orchestration**: `n8n_workflow.json`
   - **Input**: Local Folder Watcher.
   - **Action**: Wires scripts 1 → 2 → 3 together.

5. **Music Automation (Optional)**: `04_suno_automation.py`
   - **Input**: The `suno_prompt` string.
   - **Action**: Playwright script to launch a browser, go to Suno, and generate the track.

6. **QA Error Recovery Agent**:
   - **Action**: A specialized AI step configured in our pipeline to catch workflow failures. If the transcript alignment fails, Claude returns invalid JSON, or `reapy` throws a Reaper error, this "QA Agent" will catch the stack trace / output, analyze what went wrong, and either attempt to fix the payload and retry the step automatically, or halt and provide you with a plain-English explanation of exactly what broke and how to fix it.

## Proposed Changes

We will build this step-by-step starting with the critical path dependency: **Transcription**. Without highly accurate, word-level timestamps, the downstream AI and DAW processing will fail.

### Step 1: Transcription Component
#### [NEW] [01_transcribe.py](file:///c:/Users/ricar/VibeCode/voice-auto-editor/01_transcribe.py)
Script to handle the `faster-whisper` processing and `PyMuPDF` script parsing.
#### [NEW] [requirements.txt](file:///c:/Users/ricar/VibeCode/voice-auto-editor/requirements.txt)
To track Python dependencies (`faster-whisper`, `anthropic`, `reapy`, `PyMuPDF`).

### Step 2: AI Analysis Component
#### [NEW] [02_analyze.py](file:///c:/Users/ricar/VibeCode/voice-auto-editor/02_analyze.py)
Script bridging the transcript & PDF text to Claude and structuring the JSON output.

### Step 3: Reaper Automation
#### [NEW] [03_reaper_apply.py](file:///c:/Users/ricar/VibeCode/voice-auto-editor/03_reaper_apply.py)
ReaScript to manipulate the Reaper project based on your import rules and spacing logic.

### Step 4: n8n and Suno
#### [NEW] [n8n_workflow.json](file:///c:/Users/ricar/VibeCode/voice-auto-editor/n8n_workflow.json)
#### [NEW] [04_suno_automation.py](file:///c:/Users/ricar/VibeCode/voice-auto-editor/04_suno_automation.py)

---

## Engineer's Assessment (Honest Thoughts)

> [!CAUTION]
> **Honest Assessment**
> The most complex and brittle part of this workflow will be the **text alignment** phase in Claude. Mapping an imperfect transcript (produced by `faster-whisper`) that contains stutters, false starts, and repeated takes against a perfectly formatted PDF script is a challenging problem for an LLM because it has to infer *exact timing* based on the word-level timestamps from whisper. 
>
> 1. **The Claude Stage:** Claude is incredibly smart and can find the "last take" logic if we prompt it clearly and provide both the row-by-row script and the word-by-word timestamps. However, if the narrator goes "off script" for a large section, the AI might get confused about where to cut. We will mitigate this by (a) a robust system prompt with examples and (b) the confidence score schema — low-confidence cuts are skipped and flagged with red markers in Reaper rather than applied blindly.
>
>    **Token cost note:** The transcription step is 100% local (GPU). Tokens are only consumed in step 2 when the whisper JSON + PDF script are sent to Claude. This uses **API credits**, not the Claude Max Plan (web subscription). Typical cost per story is a few cents.
>
>    **Transcription hardware config:** With 64GB RAM and 12GB VRAM, use `large-v3` with `compute_type="float16"` on CUDA. This is the highest accuracy Whisper model and fits comfortably in VRAM.
> 2. **The Reaper Stage:** Your `DialogueSpacer.py` script opens a UI prompt to ask for the `500 ms` value. Because we are making this a fully automated pipeline (triggered by n8n), UI popups will block the code execution. Therefore, I propose that we simply *re-implement* the logic of `DialogueSpacer.py` directly inside `03_reaper_apply.py` and hardcode the `500 ms` gap, bypassing the interactive prompt entirely.

## Verification Plan

### Automated Tests
- Parse the current PDF and verify text extraction.
- Run `faster-whisper` on a sample short audio file to ensure word-level timestamps are mapped correctly.
- Send a mock transcript + script to Claude to verify the edit list targets the right timestamps.

### Manual Verification
- You will need to test the end-to-end `n8n` workflow on a sample story file locally.
