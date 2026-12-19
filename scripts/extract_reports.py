"""Restore the genuine Evidently HTML reports from the supplied evidence archive(s)."""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
combined = ROOT / "M3-Evidently-Reports.tar.xz"
parts = sorted((ROOT / "reports" / "evidence").glob("*.tar.xz"))
archives = [combined] if combined.is_file() else parts
if not archives:
    raise SystemExit("No report archives found; run the complete monitoring job instead.")
for archive in archives:
    print(f"Extracting {archive.name}")
    with tarfile.open(archive, mode="r:xz") as tar:
        tar.extractall(ROOT, filter="data")
reports = list((ROOT / "reports" / "generated").glob("*/*.html"))
if len(reports) != 244:
    raise SystemExit(f"Expected 244 reports; found {len(reports)}.")
print(f"Restored {len(reports)} reports. Open reports/dashboard.html.")
