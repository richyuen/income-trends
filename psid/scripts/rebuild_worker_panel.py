"""One-step rebuild of worker_panel.csv from the PSID Data Center zips.

Usage (from anywhere): python3 -I psid/scripts/rebuild_worker_panel.py ZIP_DIR OUT_DIR

ZIP_DIR holds the zips from checking out the saved carts again (ASCII data with Stata statements). Their job
numbers and file names do not matter: each zip is matched to its role by its variable list, compared with
psid/extract_varlists/. Needed: the carts that were J366052, J366057, J366062 and J367939 (J366067, pensions,
is recognized and skipped). If the zip for J367983 (two-years-back earnings) is there too, it also writes
worker_panel_oddyears.csv (odd years 2001-2021). OUT_DIR gets the unzipped extracts (_raw/), the parquet panels and worker_panel.csv;
keep it outside the repo (PSID conditions of use).

Each run unzips into a fresh _raw/ (the previous run's extractions are deleted first) and looks only at the files of
the zip being matched. Everything is built in OUT_DIR/_staging/ and moved into OUT_DIR only after every step has
succeeded, so a failed run leaves the previous release untouched. A run without J367983 deletes any older
worker_panel_oddyears.csv, so the two panels in OUT_DIR always come from the same run. MANIFEST.json in OUT_DIR
records the run: time, repo commit, the zip behind each extract (name, job number, SHA-256) and each output file.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "psid" / "scripts"
NEEDED = {"366052": "raw1", "366057": "raw2", "366062": "raw3", "367939": "raw5"}
OPTIONAL = {"367983": "raw6"}


def varlist(do_text):
    m = re.search(r"infix(.*?)using", do_text, re.S)
    return set(re.findall(r"\b(?:ER|V)\d+[A-Z0-9]*(?:_[AB])?\b", m.group(1) if m else do_text))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    zdir, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    if ROOT in out.parents or out == ROOT:
        sys.exit("OUT_DIR must be outside the repo (raw PSID data never goes in the repo)")
    ref = {f.stem.split("_")[0][1:]: set(f.read_text().split()) for f in (ROOT / "psid" / "extract_varlists").glob("J*.txt")}
    raw, stage = out / "_raw", out / "_staging"
    for d in (raw, stage):                       # this run's own folders: never reuse an earlier run's files
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    found, zips = {}, {}
    for z in sorted(zdir.glob("*.zip")):
        tmp = raw / z.stem
        tmp.mkdir()
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            for name in names:
                if Path(name).name != name or name.startswith("."):
                    sys.exit(f"{z.name}: unexpected path inside zip: {name}")
            zf.extractall(tmp)
        dos = [tmp / n for n in names if re.fullmatch(r"J\d+\.do", n)]
        if len(dos) != 1:
            print(f"skip {z.name}: no single J*.do inside")
            continue
        v = varlist(dos[0].read_text())
        job, score = max(((j, len(v & r) / len(v | r)) for j, r in ref.items()), key=lambda t: t[1])
        print(f"{z.name}: {dos[0].stem}, {len(v)} variables -> matches J{job} ({score:.0%} overlap)")
        if score < 0.95:
            sys.exit(f"{z.name} does not match any known extract closely enough")
        if job in NEEDED or job in OPTIONAL:
            if job in found:
                sys.exit(f"two zips match J{job}: {zips[job]['zip']} and {z.name}")
            found[job] = tmp
            zips[job] = {"zip": z.name, "psid_job": dos[0].stem, "sha256": sha256(z)}
    missing = [f"J{j}" for j in NEEDED if j not in found]
    if missing:
        sys.exit(f"missing extracts: {', '.join(missing)}")
    py = [sys.executable, "-I"]
    run = lambda *a: subprocess.run(py + [str(x) for x in a], check=True)
    run(SCRIPTS / "build.py", found["366052"], found["366057"], found["366062"], stage)
    run(SCRIPTS / "build_spouse_industry.py", found["367939"], stage)
    run(SCRIPTS / "build_worker_panel.py", stage)
    odd = "367983" in found
    if odd:
        run(SCRIPTS / "build_t2_earnings.py", found["367983"], stage)
        run(SCRIPTS / "build_worker_panel_odd.py", stage)
    else:
        print("no J367983 zip: odd-year file not built")

    # every step succeeded: publish the staged set as one release
    files = sorted(f for f in stage.iterdir() if f.is_file())
    if not odd:
        (out / "worker_panel_oddyears.csv").unlink(missing_ok=True)
        (out / "psid_t2_family_year.parquet").unlink(missing_ok=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    manifest = {"built": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "repo_commit": commit + ("+uncommitted changes" if dirty else ""), "odd_years_built": odd,
                "extracts": {f"J{j}": zips[j] for j in sorted(zips)},
                "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in files}}
    for f in files:
        os.replace(f, out / f.name)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    stage.rmdir()
    for f in files:
        print(f"done: {out / f.name}")
    print(f"manifest: {out / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
