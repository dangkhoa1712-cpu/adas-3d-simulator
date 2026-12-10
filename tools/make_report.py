"""Build one report from every result.json found under logs/ (all sessions)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adas3d.config import load_config  # noqa: E402
from adas3d.report import build_report  # noqa: E402

cfg = load_config()
res = []
for p in sorted((ROOT / cfg["run"]["log_dir"]).glob("*/result.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    r["log_dir"] = str(p.parent)
    res.append(r)
if not res:
    sys.exit("No result.json under logs/")
print(*build_report(res, cfg, ROOT / cfg["run"]["log_dir"]), sep="\n")
