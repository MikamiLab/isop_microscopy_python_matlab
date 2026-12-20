"""Verify the exact bytes in a Supplementary Fig. 10 release using only Python's standard library."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def verify():
    entries = {}
    for line in (ROOT / "MANIFEST_SHA256.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or name in entries or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Invalid file or checksum: " + name)
        entries[name] = digest
    if not {"data/muscle_timeseries.csv", "data/endpoint_measurements.csv", "manifest.csv", "identifier_history.csv", "analysis_settings.json","reproduce_suppfig.py"} <= entries.keys():
        raise ValueError("Incomplete manifest")
    return entries

if __name__ == "__main__":
    print("PASS:", len(verify()), "files checked")
