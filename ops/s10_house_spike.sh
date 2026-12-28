#!/usr/bin/env bash
# Spike S10 driver: harvest + CREC + measure across a list of session-days.
#
#   ops/s10_house_spike.sh 2026-10-26 2026-10-29 ...
#
# CREC and the House floor are separate calendars: the House sat on 2026-10-26 and
# 2026-10-29 but not on 2026-10-28, so the day list has to come from the session-days
# endpoint. A day with no CREC package is skipped rather than retried.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK="${WORK:-/tmp/s10}"
PY=(uv run --no-project --python 3.12)
FACE_PY=(uv run --no-project --python 3.12 --with mediapipe==1.5.0 --with numpy --with opencv-python-headless)
START="${START:-3600}"
DUR="${DUR:-300}"

run_day() {
  local day="$1"
  local out="$WORK/$day"
  mkdir -p "$out"
  if [ ! -f "$out/crec/house_words.txt" ]; then
    "${PY[@]}" python tools/vsr_data/house_align.py crec --day "$day" --out "$out/crec" \
      > "$out/crec.json" 2> "$out/crec.err" || {
      echo "$day CREC unavailable (see $out/crec.err)"; return 0; }
  fi
  if [ ! -f "$out/w$(printf '%05d' "$START")/manifest.json" ]; then
    # Sessions are not all the same length and much of a session is silent
    # procedure. Pick the window from the caption density of the day itself.
    local chosen
    chosen=$("${PY[@]}" python - "$day" "$DUR" <<'PY'
import datetime as dt, json, re, sys, urllib.request
base = "https://liveproxy-azapp-prod-eastus2-003.azurewebsites.net"
day, dur = sys.argv[1], float(sys.argv[2])
events = json.load(urllib.request.urlopen(f"{base}/broadcastevents/{day.replace('-', '')}"))
if not events:
    raise SystemExit(1)
event = events[0]
def sec(value):
    t = dt.datetime.fromisoformat(value)
    return t.hour*3600 + t.minute*60 + t.second
span = sec(event["endDate"]) - sec(event["startDate"])
# Pick the densest window on the caption clock, then convert to the video clock
# with the VTT NOTE offset. A third-of-the-session window lands on votes and
# prayers, which are silent and useless for lip reading.
vtt_url = None
for f in event.get("asset", {}).get("files", []):
    if f.get("type") == "WebVTT":
        vtt_url = f.get("url")
        break
if vtt_url:
    text = urllib.request.urlopen(vtt_url).read().decode("utf-8", errors="replace")
    note = re.search(r"CAPTIONS TIME OFFSET:\s*([0-9:.]+)", text)
    offset = 0.0
    if note:
        h, m, s = (note.group(1).split(":") + ["0", "0"])[:3]
        offset = int(h)*3600 + int(m)*60 + float(s)
    stamps = [int(a)*3600 + int(b)*60 + int(c)
              for a, b, c in re.findall(r"(\d+):(\d\d):(\d\d)[.,]\d+\s*-->", text)]
    if stamps:
        step = 60
        best, best_count = offset + 60.0, -1
        buckets = {}
        for t in stamps:
            buckets[t // step] = buckets.get(t // step, 0) + 1
        # Densest 5-minute stretch of captions.
        span_buckets = max(1, int(300 // step))
        for b in sorted(buckets):
            count = sum(buckets.get(b + i, 0) for i in range(span_buckets))
            if count > best_count:
                best_count = count
                best = b * step
        chosen = max(60.0, best + offset - 30.0)
        chosen = min(chosen, max(60.0, span - dur - 10.0))
        print(int(chosen))
        raise SystemExit(0)
start = max(60.0, min(span / 3.0, span - dur - 10.0))
print(int(start) if start > 0 else 60)
PY
)
    local win
    win=$("${PY[@]}" python -c "print(f'w{int($chosen):05d}')")
    if [ ! -f "$out/$win/manifest.json" ]; then
      "${PY[@]}" python tools/vsr_data/house_fetch.py fetch --day "$day" "$WORK" \
        --start "$chosen" --duration "$DUR" --resolution 640 \
        > "$out/fetch.json" 2> "$out/fetch.err" || {
        echo "$day FETCH failed (see $out/fetch.err)"; return 0; }
    fi
  fi
  echo "$day harvested"
}

for day in "$@"; do
  run_day "$day"
done
echo "=== harvest done"
for day in "$@"; do
  [ -f "$WORK/$day/crec/house_words.txt" ] || continue
  "${FACE_PY[@]}" python tools/vsr_data/house_spike.py measure --work "$WORK" --day "$day" \
    > "$WORK/$day/spike.out" 2> "$WORK/$day/spike.err" &
done
wait
echo "=== measure done"
"${PY[@]}" python tools/vsr_data/house_spike.py report --work "$WORK" > "$WORK/report.json"
"${PY[@]}" python - <<'PY'
import json, os, pathlib
work = pathlib.Path(os.environ.get("WORK", "/tmp/s10"))
print(f"{'day':12} {'window':8} {'offset':>8} {'drift':>7} {'res_med':>8} {'p90':>8} "
      f"{'anchors':>8} {'mono':>6} {'frontal':>8} {'1face':>7} {'sess_h':>7} {'spk':>5}")
for path in sorted(work.glob("*/spike.json")):
    d = json.loads(path.read_text())
    for w in d.get("windows", []):
        off = w.get("caption_offset", {})
        cm = w.get("crec_mapping", {})
        fy = w.get("face_yield", {})
        sp = d.get("speaker_diversity") or {}
        print(f"{d['day']:12} {w.get('window',''):8} "
              f"{off.get('offset_s') or 0:8.1f} {off.get('drift_s') or 0:7.2f} "
              f"{(cm.get('residual_median_s') or 0):8.2f} {(cm.get('residual_p90_s') or 0):8.2f} "
              f"{cm.get('anchors', 0):8} {cm.get('monotone_fraction', 0):6.3f} "
              f"{fy.get('frontal_face_fraction', 0):8.4f} {fy.get('one_face_fraction', 0):7.4f} "
              f"{d.get('session_hours') or 0:7.2f} {sp.get('distinct_speakers', 0):5}")
PY
