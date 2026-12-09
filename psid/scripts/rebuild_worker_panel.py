"""One-step rebuild of worker_panel.csv from the PSID Data Center zips.

Usage (from anywhere): python3 -I psid/scripts/rebuild_worker_panel.py ZIP_DIR OUT_DIR

ZIP_DIR holds the zips from checking out the saved carts again (ASCII data with Stata statements). Their job
numbers and file names do not matter: each zip is matched to its role by its variable list, compared with
psid/extract_varlists/. Needed: the carts that were J366052, J366057, J366062 and J367939 (J366067, pensions,
is recognized and skipped). If the zip for J367983 (two-years-back earnings) is there too, it also writes
worker_panel_oddyears.csv (odd years 2001-2021), and with the zip for J368162 (self-employment, extract 7) it
fills the panel's self-employment columns. OUT_DIR gets the unzipped extracts (_raw/), the parquet panels and worker_panel.csv;
keep it outside the repo (PSID conditions of use).

Each run works in its own new folder, OUT_DIR/.rebuild-<time>-<random>/ (unzipped extracts in raw/, outputs in
stage/), and deletes only that folder when it ends; it never deletes a folder by a fixed name, and it refuses a ZIP_DIR
inside OUT_DIR's working folders. Only the files of the zip being matched are looked at.

Publishing is all-or-nothing. The release is the set of output files (RELEASE) plus MANIFEST.json. After every build
step has succeeded, the files of the current release are first moved aside into OUT_DIR/.previous-<time>-<random>/,
then the new ones are moved in, MANIFEST.json last. If any move fails (a file open in another program, say), every
file already moved is put back, so OUT_DIR again holds the complete previous release; the script then stops with an
error. If even the rollback cannot finish, the error names the folder holding the previous release. A run without
J367983 has no odd-year file in its release, so the older one is moved aside with the rest and the two panels in
OUT_DIR always come from the same run. The previous release is kept in .previous-*/ until the next successful run.
MANIFEST.json records the run: time, repo commit, the zip behind each extract (name, job number, SHA-256) and each
output file.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "psid" / "scripts"
NEEDED = {"366052": "raw1", "366057": "raw2", "366062": "raw3", "367939": "raw5"}
OPTIONAL = {"367983": "raw6", "368162": "raw7"}
# every file a run can publish; a name missing from a run's output is removed from OUT_DIR (moved aside) with the rest
RELEASE = ["psid_family_year.parquet", "psid_person_year.parquet",
           "psid_spouse_industry_family_year.parquet", "worker_panel.csv", "psid_t2_family_year.parquet",
           "worker_panel_oddyears.csv", "psid_selfemp_family_year.parquet"]
WORK_PREFIXES = (".rebuild-", ".previous-", "_raw", "_staging")   # _raw/_staging: folders of earlier versions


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
    zdir, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    if ROOT in out.parents or out == ROOT:
        sys.exit("OUT_DIR must be outside the repo (raw PSID data never goes in the repo)")
    if not zdir.is_dir():
        sys.exit(f"ZIP_DIR not found: {zdir}")
    rel = zdir.relative_to(out).parts if out in zdir.parents else ()
    if rel and rel[0].startswith(WORK_PREFIXES):
        sys.exit(f"ZIP_DIR {zdir} is inside the rebuild's working folder {out / rel[0]}: move the zips elsewhere")
    ref = {f.stem.split("_")[0][1:]: set(f.read_text().split()) for f in (ROOT / "psid" / "extract_varlists").glob("J*.txt")}
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".rebuild-{time.strftime('%Y%m%d-%H%M%S')}-", dir=out))
    try:
        build_and_publish(zdir, out, work, ref)
    finally:
        shutil.rmtree(work, ignore_errors=True)   # only this run's own, newly created folder


def build_and_publish(zdir, out, work, ref):
    raw, stage = work / "raw", work / "stage"
    raw.mkdir()
    stage.mkdir()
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
    if "368162" in found:
        run(SCRIPTS / "build_selfemp.py", found["368162"], stage)
    else:
        print("no J368162 zip: self-employment columns left missing")
    run(SCRIPTS / "build_worker_panel.py", stage)
    odd = "367983" in found
    if odd:
        run(SCRIPTS / "build_t2_earnings.py", found["367983"], stage)
        run(SCRIPTS / "build_worker_panel_odd.py", stage)
    else:
        print("no J367983 zip: odd-year file not built")

    # every step succeeded: publish the staged set as one release
    files = sorted(f for f in stage.iterdir() if f.is_file())
    unknown = [f.name for f in files if f.name not in RELEASE]
    if unknown:
        sys.exit(f"unexpected output files {unknown}: add them to RELEASE")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    manifest = {"built": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "repo_commit": commit + ("+uncommitted changes" if dirty else ""), "odd_years_built": odd,
                "extracts": {f"J{j}": zips[j] for j in sorted(zips)},
                "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in files}}
    (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    names = [f.name for f in files] + ["MANIFEST.json"]
    prev = publish(stage, out, names)
    for old in out.glob(".previous-*"):            # keep only the release just replaced
        if old.is_dir() and old != prev:
            shutil.rmtree(old, ignore_errors=True)
    for n in names:
        print(f"done: {out / n}")
    print(f"previous release kept in {prev}")


def publish(stage, out, names):
    """Swap the release in OUT_DIR for the files `names` in `stage`, all or nothing. Returns the folder that holds the
    previous release. On any failure every move made so far is undone and the error is raised again."""
    prev = Path(tempfile.mkdtemp(prefix=f".previous-{time.strftime('%Y%m%d-%H%M%S')}-", dir=out))
    moved_aside, moved_in = [], []
    try:
        for n in RELEASE + ["MANIFEST.json"]:          # 1. move the whole current release aside
            if (out / n).exists():
                os.replace(out / n, prev / n)
                moved_aside.append(n)
        for n in names:                                # 2. move the new release in, manifest last
            os.replace(stage / n, out / n)
            moved_in.append(n)
    except BaseException as err:
        failed = []
        for n in reversed(moved_in):                   # undo 2, then 1
            try:
                os.replace(out / n, stage / n)
            except OSError:
                failed.append(n)
        for n in reversed(moved_aside):
            try:
                os.replace(prev / n, out / n)
            except OSError:
                failed.append(n)
        if failed:
            raise RuntimeError(f"publishing failed ({err}) and the rollback could not restore {failed}: the previous "
                               f"release is in {prev}; copy it back into {out} by hand") from err
        prev.rmdir()
        raise RuntimeError(f"publishing failed ({err}); {out} still holds the previous release unchanged") from err
    return prev

if __name__ == "__main__":
    main()
