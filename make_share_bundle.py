"""Zip the kit for sending to a buddy coder or the CLIF sites: code only, never data or outputs.

    uv run python make_share_bundle.py            # -> ../Temp_Variable_CLIF_sharable_<date>.zip
    uv run python make_share_bundle.py out.zip    # -> out.zip

Includes only an allow-list of files (below). Everything else is left out, in particular
config/config.json, output/ (patient-level and shared outputs), any __marimo__/ folder (saved
notebook views can hold results), .venv/, and the coordinating center's site, demo and pooled
outputs. Stops if a left-out pattern slips into the list, or if a file's text holds something that
must not travel: a home-folder path, an e-mail address, or a count copied from this site's shared
outputs (e.g. a real table pasted into a test as an example).
"""

import datetime
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCLUDE = [
    "README.md", "BUDDY_CODER_GUIDE.md", "BUDDY_TEST_REPORT.md", "pyproject.toml", "uv.lock", ".python-version",
    ".gitignore", "run_all.py", "make_share_bundle.py", ".vscode/settings.json", "config/config_template.json",
    "code/*.py", "utils/*.py", "tests/*.py", "guides/*.md",
    "coordinating_center/pool_sites.py", "coordinating_center/README.md", "coordinating_center/site_outputs/README.md",
]
NEVER = ("config/config.json", "output/", "__marimo__", ".venv", "site_outputs/", "demo_site_outputs", "pooled_outputs",
         ".parquet", ".csv")

files = sorted({p for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
rel = [p.relative_to(ROOT).as_posix() for p in files]
bad = [r for r in rel if any(n in r for n in NEVER) and not r.endswith("site_outputs/README.md")]
if bad:
    raise SystemExit(f"Refusing to bundle: {bad}")

# Content check. Real counts are the comma-formatted numbers (>= 1,000) in this site's shared CSVs;
# examples in code and tests must use invented numbers instead.
# (the folder names are split so this line does not match itself)
PATTERNS = {"home-folder path": re.compile("(/" "Users/|/" "home/|" r"[A-Za-z]:\\+Users)"),
            "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")}
real = set()
for csv in (ROOT / "output" / "final_no_phi").glob("*/*.csv"):   # shared (aggregate) tables only
    real |= set(re.findall(r"\b\d{1,3}(?:,\d{3})+\b", csv.read_text(encoding="utf-8", errors="replace")))
found = []
for p, r in zip(files, rel):
    text = p.read_text(encoding="utf-8", errors="replace")
    found += [f"{r}: {what}" for what, pat in PATTERNS.items() if pat.search(text)]
    found += [f"{r}: count {n} also appears in this site's outputs" for n in sorted(real)
              if re.search(rf"(?<![\d,]){re.escape(n)}(?![\d,])", text)]
if found:
    raise SystemExit("Refusing to bundle (remove or replace these first):\n  " + "\n  ".join(found[:20]))
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / f"{ROOT.name}_{datetime.date.today():%Y-%m-%d}.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p, r in zip(files, rel):
        z.write(p, f"{ROOT.name}/{r}")
print(f"✔ {len(files)} files -> {out}")
