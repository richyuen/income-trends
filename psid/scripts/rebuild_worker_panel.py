"""One-step rebuild of worker_panel.csv from the PSID Data Center zips.

Usage (from anywhere): python3 -I psid/scripts/rebuild_worker_panel.py ZIP_DIR OUT_DIR

ZIP_DIR holds the zips from checking out the saved carts again (ASCII data with Stata statements). Their job
numbers and file names do not matter: each zip is matched to its role by its variable list, compared with
psid/extract_varlists/. Needed: the carts that were J366052, J366057, J366062 and J367939 (J366067, pensions,
is recognized and skipped). If the zip for J367983 (two-years-back earnings) is there too, it also writes
worker_panel_oddyears.csv (odd years 2001-2021). OUT_DIR gets the unzipped extracts (_raw/), the parquet panels and worker_panel.csv;
keep it outside the repo (PSID conditions of use).
"""
import re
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


def main():
    zdir, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    if ROOT in out.parents or out == ROOT:
        sys.exit("OUT_DIR must be outside the repo (raw PSID data never goes in the repo)")
    ref = {f.stem.split("_")[0][1:]: set(f.read_text().split()) for f in (ROOT / "psid" / "extract_varlists").glob("J*.txt")}
    found = {}
    for z in sorted(zdir.glob("*.zip")):
        tmp = out / "_raw" / z.stem
        tmp.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if Path(name).name != name or name.startswith("."):
                    sys.exit(f"{z.name}: unexpected path inside zip: {name}")
            zf.extractall(tmp)
        dos = [f for f in tmp.glob("J*.do") if re.fullmatch(r"J\d+\.do", f.name)]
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
                sys.exit(f"two zips match J{job}: {found[job].name} and {tmp.name}")
            found[job] = tmp
    missing = [f"J{j}" for j in NEEDED if j not in found]
    if missing:
        sys.exit(f"missing extracts: {', '.join(missing)}")
    py = [sys.executable, "-I"]
    run = lambda *a: subprocess.run(py + [str(x) for x in a], check=True)
    run(SCRIPTS / "build.py", found["366052"], found["366057"], found["366062"], out)
    run(SCRIPTS / "build_spouse_industry.py", found["367939"], out)
    run(SCRIPTS / "build_worker_panel.py", out)
    print(f"done: {out / 'worker_panel.csv'}")
    if "367983" in found:
        run(SCRIPTS / "build_t2_earnings.py", found["367983"], out)
        run(SCRIPTS / "build_worker_panel_odd.py", out)
        print(f"done: {out / 'worker_panel_oddyears.csv'}")
    else:
        print("no J367983 zip: odd-year file not built")


if __name__ == "__main__":
    main()
