#!/usr/bin/env python3
"""Re-download the exact wheels of one pool from PyPI and check sha256. Usage: fetch_wheels.py wheels_lock/<pool>.txt OUTDIR"""
import hashlib, json, sys, urllib.request
from pathlib import Path
lock, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for line in lock.read_text().split("\n"):
    if not line.strip(): continue
    name, sha = line.split(" sha256=")
    dist, ver = name.split("-")[0], name.split("-")[1]
    meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{dist}/{ver}/json"))
    url = next(u["url"] for u in meta["urls"] if u["filename"] == name)
    data = urllib.request.urlopen(url).read()
    assert hashlib.sha256(data).hexdigest() == sha, name
    (out / name).write_bytes(data); print("ok", name)
