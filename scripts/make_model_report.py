"""CLI: render reports/MODEL_COMPARISON.md from saved experiment results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT  # noqa: E402
from src.experiments import report  # noqa: E402

if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else "m4_*.json"
    out_name = sys.argv[2] if len(sys.argv) > 2 else "MODEL_COMPARISON.md"
    md = report.build(ROOT / "reports" / "experiments", pattern)
    (ROOT / "reports" / out_name).write_text(md)
    print(md[:600])
