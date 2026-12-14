"""Put the newest replay viewer around replays you already recorded (keeps their games).

  python tools\\rewrap_replay.py                       (every .html in results\\replays)
  python tools\\rewrap_replay.py results\\replays\\x.html
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tpl = (ROOT / "tools" / "replay_viewer.html").read_text(encoding="utf-8")
files = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "results" / "replays").glob("*.html"))
for f in files:
    html = f.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});\nconst COLORS", html, re.S)
    if not m:
        print(f"skipped (no replay data): {f}")
        continue
    f.write_text(tpl.replace("/*REPLAY_DATA*/null", m.group(1)), encoding="utf-8")
    print(f"updated: {f}")
