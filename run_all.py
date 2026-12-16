"""Run the whole kit in order, as plain scripts, then audit and style the shared outputs.

Usage (from this folder):   uv run python run_all.py
                            uv run python run_all.py --from 11     # resume at notebook 11

Order (each step reads what the earlier ones wrote):
    code/00_ ... 10_            main study (cohort -> QC -> outliers -> features -> analysis)
    code/11_temperature_measurement.py, 12_fever_by_year.py
    code/D1_data_quality_checks.py
    code/D2_disclosure_audit.py  re-reads every shared CSV and prints any count of 1-10 that could
                                 be worked out by subtraction (must print "no derivable counts")
Stops at the first notebook that fails, so later notebooks never run on incomplete inputs.
Each notebook can also be opened on its own with `uv run marimo edit code/<notebook>.py`
once the earlier ones have run.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
# UTF-8 everywhere, so the ▶ / ✔ / ✖ markers and the °C / ≤ / ≥ in the outputs also work on Windows
# (whose default for redirected output and files is not UTF-8).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

notebooks = sorted(CODE.glob("[0-9][0-9]_*.py")) + [CODE / "D1_data_quality_checks.py"]
if "--from" in sys.argv:
    start = sys.argv[sys.argv.index("--from") + 1]
    notebooks = [nb for nb in notebooks if nb.name >= start or nb.name.startswith("D")]

t0 = time.time()
for nb in notebooks:
    start = time.time()
    print(f"▶ {nb.name} ...", flush=True)
    result = subprocess.run([sys.executable, str(nb)], cwd=ROOT, env=ENV)
    if result.returncode != 0:
        sys.exit(f"✖ {nb.name} failed (exit code {result.returncode}). Fix it before running later notebooks.")
    print(f"  done in {time.time() - start:.0f} s")

from utils.config import OUTPUT_PARTS, load_config  # noqa: E402
from utils.outputs import write_tables_html  # noqa: E402

cfg = load_config()
# Styled copy of every shared table, one HTML file per part, built from the protected CSVs.
for part in OUTPUT_PARTS:
    folder = cfg.for_part(part).final_dir
    if any(folder.glob("*.csv")):
        write_tables_html(folder, cfg.file_prefix)

print("▶ D2_disclosure_audit.py ...", flush=True)
audit = subprocess.run([sys.executable, str(CODE / "D2_disclosure_audit.py"), str(cfg.final_root)], cwd=ROOT, env=ENV)
print(f"\n✔ {len(notebooks)} notebooks finished in {(time.time() - t0) / 60:.1f} min. "
      f"Shared files: {cfg.final_root.relative_to(ROOT) if cfg.final_root.is_relative_to(ROOT) else cfg.final_root}/")
if audit.returncode != 0:
    sys.exit("✖ The disclosure audit did not pass (see the lines marked ✖ above). Do not share until fixed.")
print("✔ Disclosure audit clean. Review the files (README.md, 'Before you share') before sending them.")
