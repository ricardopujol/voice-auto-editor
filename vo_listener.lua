-- VO Auto-Editor Listener
-- Run this ONCE from REAPER's Actions menu (Actions > Load ReaScript > select this file > Run).
-- It stays alive in the background using reaper.defer() and watches for a trigger file
-- dropped by the Python pipeline. When found, it executes vo_auto_edit.lua automatically.

local TRIGGER_FILE = reaper.GetResourcePath() .. "/Scripts/vo_trigger.txt"

local function check_for_trigger()
  local f = io.open(TRIGGER_FILE, "r")
  if f then
    local script_path = f:read("*l")
    f:close()
    os.remove(TRIGGER_FILE)
    if script_path and script_path ~= "" then
      local ok, load_err = pcall(dofile, script_path)
      if not ok then
        reaper.ShowMessageBox(
          "VO Pipeline error while running script:\n" .. tostring(load_err),
          "VO Auto-Editor Error", 0
        )
      end
    end
  end
  reaper.defer(check_for_trigger)
end

reaper.defer(check_for_trigger)
reaper.ShowConsoleMsg("[VO Listener] Running — waiting for pipeline trigger...\n")
