"""Annual state unemployment rates (BLS LAUS, seasonally adjusted monthly series LASST<fips>0000000000003, averaged over
the year) for 1976-2025, through the BLS public data API v2 (no key: 25 series and 10 years per request).
Writes tech_risk/output/state_unemp.csv (state_fips, year, ur, n_months). The bulk download site refuses scripts."""
import json, os, time, urllib.request
import pandas as pd

FIPS = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
        34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56]
OUT = os.path.join(os.path.dirname(__file__), "..", "output", "state_unemp.csv")


def fetch(series, y0, y1):
    body = json.dumps({"seriesid": series, "startyear": str(y0), "endyear": str(y1)}).encode()
    for a in range(4):
        try:
            req = urllib.request.Request("https://api.bls.gov/publicAPI/v2/timeseries/data/", data=body,
                                         headers={"Content-type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=60))
            if r["status"] != "REQUEST_SUCCEEDED":
                raise RuntimeError(r.get("message"))
            return r["Results"]["series"]
        except Exception as e:
            print("retry", a, e, flush=True)
            time.sleep(5 * (a + 1))
    raise RuntimeError("BLS API failed")


def main():
    rows = []
    ids = {f"LASST{f:02d}0000000000003": f for f in FIPS}
    keys = list(ids)
    for b in range(0, len(keys), 25):
        for y0 in range(1976, 2026, 10):
            for s in fetch(keys[b:b + 25], y0, min(y0 + 9, 2025)):
                for d in s["data"]:
                    if d["period"].startswith("M") and d["period"] != "M13" and d["value"] not in ("-", ""):
                        rows.append((ids[s["seriesID"]], int(d["year"]), float(d["value"])))
            print("batch", b, y0, len(rows), flush=True)
    m = pd.DataFrame(rows, columns=["state_fips", "year", "ur"])
    a = m.groupby(["state_fips", "year"]).ur.agg(["mean", "size"]).reset_index()
    a.columns = ["state_fips", "year", "ur", "n_months"]
    a.to_csv(OUT, index=False, float_format="%.4g")
    print("wrote", OUT, len(a))


if __name__ == "__main__":
    main()
