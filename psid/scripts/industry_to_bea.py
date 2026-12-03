"""Crosswalk from PSID industry codes (1970, 2000 and 2012 Census codes) to BEA fixed-asset industries.

Usage: python3 -I psid/scripts/industry_to_bea.py CENSUS_XWALK_XLS
  CENSUS_XWALK_XLS = industry-crosswalk-90-00-02-07-12.xls (Census Bureau)
Writes psid/crosswalks/industry_to_bea.csv: one row per (vintage, code, bea_code) with a weight (weights of a code
sum to 1; a Census code that spans several BEA industries gets equal weights).

BEA industries are the 74 private industries of BEA's detailed fixed-asset tables (2017 NAICS basis).
- Census 2000 and 2012 codes: through the NAICS codes the Census crosswalk lists for each category.
- 1970 Census codes (surveys 1968-2001): mapped by hand by title (table T1970 below; the 1970 code list as in
  IPUMS IND1970).
- Government (public administration, postal service) and private households have no BEA private-industry
  equivalent: bea_code "GOV" or "HH", no intensity.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "psid" / "crosswalks" / "industry_to_bea.csv"

BEA = {  # code: title (BEA detailed fixed assets, private industries)
    "110C": "Farms", "113F": "Forestry, fishing, and related activities", "2110": "Oil and gas extraction",
    "2120": "Mining, except oil and gas", "2130": "Support activities for mining", "2211": "Electric power",
    "2212": "Natural gas distribution", "2213": "Water, sewage, and other systems", "2300": "Construction",
    "3210": "Wood products", "3270": "Nonmetallic mineral products", "3310": "Primary metals",
    "3320": "Fabricated metal products", "3330": "Machinery", "3340": "Computer and electronic products",
    "3350": "Electrical equipment, appliances, and components", "336M": "Motor vehicles, bodies and trailers, and parts",
    "336O": "Other transportation equipment", "3370": "Furniture and related products",
    "3380": "Medical equipment and supplies", "3390": "Other manufacturing", "3110": "Food manufacturing",
    "3120": "Beverage and tobacco products", "313T": "Textile mills and textile product mills",
    "315A": "Apparel and leather and allied products", "3220": "Paper products",
    "3230": "Printing and related support activities", "3240": "Petroleum and coal products",
    "3250": "Chemical products", "3260": "Plastics and rubber products", "4210": "Wholesale trade, durable goods",
    "4220": "Wholesale trade, nondurable goods", "4410": "Motor vehicle and parts dealers",
    "4450": "Food and beverage stores", "4520": "General merchandise stores", "442R": "Other retail",
    "4810": "Air transportation", "4820": "Railroad transportation", "4830": "Water transportation",
    "4840": "Truck transportation", "4850": "Transit and ground passenger transportation",
    "4860": "Pipeline transportation", "487S": "Other transportation and support activities",
    "4930": "Warehousing and storage", "5110": "Publishing industries (including software)",
    "5120": "Motion picture and sound recording industries", "5130": "Broadcasting and telecommunications",
    "5140": "Information and data processing services", "5210": "Federal Reserve banks",
    "5221": "Depository credit intermediation", "5223": "Other intermediation",
    "5229": "Nondepository credit intermediation", "5230": "Securities, commodity contracts, and investments",
    "524A": "Insurance carriers", "5243": "Insurance agencies, brokers, and related", "5250": "Funds, trusts, and other financial vehicles",
    "5310": "Real estate", "5320": "Rental and leasing services and lessors of intangible assets",
    "5411": "Legal services", "5415": "Computer systems design and related services",
    "5412": "Miscellaneous professional, scientific, and technical services",
    "5500": "Management of companies and enterprises", "5610": "Administrative and support services",
    "5620": "Waste management and remediation services", "6100": "Educational services",
    "6210": "Ambulatory health care services", "622H": "Hospitals", "6230": "Nursing and residential care facilities",
    "6240": "Social assistance", "711A": "Performing arts, spectator sports, museums, and related activities",
    "7130": "Amusements, gambling, and recreation industries", "7210": "Accommodation",
    "7220": "Food services and drinking places", "8100": "Other services, except government",
    "5110X": "Publishing except software (printing industry values as proxy)",
    "5412X": "Professional and technical services except scientific R&D services (excl. R&D-services R&D)",
    "3250X": "Chemical products except pharmaceuticals (excl. pharmaceutical R&D)",
    "336OX": "Other transportation equipment except aerospace (excl. aerospace R&D)",
    "6100X": "Educational services except colleges and universities (excl. university R&D)",
    "GOV": "Government (no BEA private-industry match)", "HH": "Private households (no BEA private-industry match)",
}

# NAICS prefix -> BEA code (the longest matching prefix wins)
NAICS_BEA = [("111", "110C"), ("112", "110C"), ("113", "113F"), ("114", "113F"), ("115", "113F"),
             ("211", "2110"), ("212", "2120"), ("213", "2130"), ("2211", "2211"), ("2212", "2212"), ("2213", "2213"),
             ("23", "2300"), ("321", "3210"), ("327", "3270"), ("331", "3310"), ("332", "3320"), ("333", "3330"),
             ("334", "3340"), ("335", "3350"), ("3361", "336M"), ("3362", "336M"), ("3363", "336M"),
             ("3364", "336O"), ("3365", "336O"), ("3366", "336O"), ("3369", "336O"), ("337", "3370"),
             ("3391", "3380"), ("3399", "3390"), ("311", "3110"), ("312", "3120"), ("313", "313T"), ("314", "313T"),
             ("315", "315A"), ("316", "315A"), ("322", "3220"), ("323", "3230"), ("324", "3240"), ("325", "3250"),
             ("326", "3260"), ("421", "4210"), ("422", "4220"), ("423", "4210"), ("424", "4220"), ("425", "4210"),
             ("441", "4410"), ("445", "4450"), ("452", "4520"), ("455", "4520"),
             ("442", "442R"), ("443", "442R"), ("444", "442R"), ("446", "442R"), ("447", "442R"), ("448", "442R"),
             ("451", "442R"), ("453", "442R"), ("454", "442R"), ("456", "442R"), ("457", "442R"), ("458", "442R"),
             ("459", "442R"), ("481", "4810"), ("482", "4820"), ("483", "4830"), ("484", "4840"), ("485", "4850"),
             ("486", "4860"), ("487", "487S"), ("488", "487S"), ("491", "GOV"), ("492", "487S"), ("493", "4930"),
             ("511", "5110"), ("512", "5120"), ("513", "5130"), ("515", "5130"), ("516", "5130"), ("517", "5130"),
             ("514", "5140"), ("518", "5140"), ("519", "5140"), ("521", "5210"), ("5221", "5221"), ("5222", "5229"),
             ("5223", "5223"), ("523", "5230"), ("5241", "524A"), ("5242", "5243"), ("525", "5250"),
             ("531", "5310"), ("532", "5320"), ("533", "5320"), ("5411", "5411"), ("5415", "5415"), ("541", "5412"),
             ("55", "5500"), ("561", "5610"), ("562", "5620"), ("61", "6100"), ("621", "6210"), ("622", "622H"),
             ("623", "6230"), ("624", "6240"), ("711", "711A"), ("712", "711A"), ("713", "7130"), ("721", "7210"),
             ("722", "7220"), ("811", "8100"), ("812", "8100"), ("813", "8100"), ("814", "HH"), ("92", "GOV")]


def naics_to_bea(s):
    """NAICS text from the Census crosswalk ('3361, 3362', '4239 exc. 42393', 'Part of 42', '332992-332995')
    -> {bea: weight}. A token coarser than every BEA prefix (e.g. 'Part of 42') spreads equally over the BEA
    industries inside it. Exclusions ('exc. ...') are dropped: they never move a category to another BEA industry
    except where listed as their own category."""
    s = s.replace("*", "").replace("Pts.", "").replace("pt.", "")
    s = s.split("exc")[0]          # excluded subcodes follow 'exc.'; all are in the same BEA industry
    toks = []
    for part in re.split(r"[,;]| and ", s.replace("Part of", "")):
        part = part.strip()
        m = re.match(r"(\d{2,6})(?:-(\d{2,6}))?", part)
        if not m:
            continue
        a, b = m.group(1), m.group(2)
        if b and len(a) == 2 and len(b) == 2:          # 31-33, 44-45
            toks += [str(k) for k in range(int(a), int(b) + 1)]
        else:
            toks.append(a)
    out = {}
    for t in toks:
        fine = [(p, b) for p, b in NAICS_BEA if t.startswith(p)]
        if fine:
            hits = [max(fine, key=lambda pb: len(pb[0]))[1]]
        else:
            hits = sorted({b for p, b in NAICS_BEA if p.startswith(t) and b not in ("GOV", "HH")})
        for h in hits:
            out[h] = out.get(h, 0) + 1 / len(hits) / len(toks)
    return out


# 1970 Census industry codes -> BEA. A string 'A|B' splits equally.
T1970 = {
    17: "110C", 18: "113F", 19: "5610", 27: "113F", 28: "113F", 29: "110C",
    47: "2120", 48: "2120", 49: "2110", 57: "2120", 58: "2110|2120|2130",
    67: "2300", 68: "2300", 69: "2300", 77: "2300", 78: "2300",
    107: "113F", 108: "3210", 109: "3210", 118: "3370", 119: "3270", 127: "3270", 128: "3270", 137: "3270", 138: "3270",
    139: "3310", 147: "3310", 148: "3310", 149: "3310", 157: "3320", 158: "3320", 159: "3320", 167: "3320", 168: "3320",
    169: "3310|3320", 177: "3330", 178: "3330", 179: "3330", 187: "3330", 188: "3340", 189: "3340", 197: "3330",
    198: "3330", 199: "3350", 207: "3340", 208: "3350", 209: "3350", 219: "336M", 227: "336O", 228: "336O",
    229: "336O", 237: "3210", 238: "336O", 239: "3340", 247: "3380", 248: "3330", 249: "3340", 257: "3340|3380",
    258: "3320", 259: "3390",
    268: "3110", 269: "3110", 278: "3110", 279: "3110", 287: "3110", 288: "3110", 289: "3120", 297: "3110",
    298: "3110", 299: "3120", 307: "313T", 308: "313T", 309: "313T", 317: "313T", 318: "313T", 319: "315A",
    327: "313T", 328: "3220", 329: "3220", 337: "3220", 338: "5110", 339: "3230|5110", 347: "3250", 348: "3250",
    349: "3250", 357: "3250", 358: "3250", 359: "3250", 367: "3250", 368: "3250", 369: "3250", 377: "3240",
    378: "3240", 379: "3260", 387: "3260", 388: "315A", 389: "315A", 397: "315A",
    407: "4820", 408: "4850", 409: "4850", 417: "4840", 418: "4930", 419: "4830", 427: "4810", 428: "4860",
    429: "487S", 447: "5130", 448: "5130", 449: "5130", 467: "2211", 468: "2211|2212", 469: "2212", 477: "2213",
    478: "5620", 479: "2213",
    507: "4210", 508: "4220", 509: "4220", 527: "4220", 528: "4220", 529: "4210", 537: "4210", 538: "4210",
    539: "4210", 557: "4210", 558: "4220", 559: "4210", 567: "4220", 568: "4220", 569: "4210", 587: "4210|4220",
    588: "4210|4220",
    607: "442R", 608: "442R", 609: "4520", 617: "4520", 618: "442R", 619: "442R", 627: "4520", 628: "4450",
    629: "4450", 637: "4450", 638: "4450", 639: "4410", 647: "4410", 648: "442R", 649: "4410", 657: "442R",
    658: "442R", 667: "442R", 668: "442R", 669: "7220", 677: "442R", 678: "4450", 679: "442R", 687: "442R",
    688: "442R", 689: "442R", 697: "442R", 698: "442R",
    707: "5221", 708: "5229", 709: "5230", 717: "524A|5243", 718: "5310",
    727: "5412", 728: "5610", 729: "5412", 737: "5610", 738: "5412", 739: "5415", 747: "5610", 748: "5610",
    749: "5320", 757: "8100", 758: "8100", 759: "8100",
    769: "HH", 777: "7210", 778: "7210", 779: "8100", 787: "8100", 788: "8100", 789: "8100", 797: "8100", 798: "8100",
    807: "5120", 808: "7130", 809: "7130|711A",
    828: "6210", 829: "6210", 837: "6210", 838: "622H", 839: "6230", 847: "6210", 848: "6210", 849: "5411",
    857: "6100", 858: "6100", 859: "5140", 867: "6100", 868: "6100", 869: "711A", 877: "8100", 878: "6240",
    879: "6230", 887: "8100", 888: "5412", 889: "5412", 897: "5412",
    907: "GOV", 917: "GOV", 927: "GOV", 937: "GOV",
}
MFG = "3210|3270|3310|3320|3330|3340|3350|336M|336O|3370|3380|3390|3110|3120|313T|315A|3220|3230|3240|3250|3260"
T1970[398] = MFG   # manufacturing, not specified: spread over all manufacturing (as Census 2000 code 399)
# 'Allocated' and other 'not specified' 1970 codes left unmapped: 267, 399, 499, 599, 699, 719, 767, 799, 817, 899, 947.

# PSID original 2-digit codes (surveys 1971-1980, the fallback for people without a 3-digit retrospective code).
# Coarse: most span several BEA industries, split equally.
T2D = {11: "110C|113F", 21: "2110|2120|2130", 30: "3310|3320", 31: "3330|3340|3350", 32: "336M|336O",
       33: "3210|3270|3370|3380|3390", 34: "3210|3270|3310|3320|3330|3340|3350|336M|336O|3370|3380|3390",
       40: "3110", 41: "3120", 42: "313T|315A", 43: "3220", 44: "3250|3240", 45: "3260|315A",
       46: "3110|3120|313T|315A|3220|3230|3240|3250|3260", 49: MFG, 51: "2300",
       55: "4810|4820|4830|4840|4850|4860|487S|4930", 56: "5130", 57: "2211|2212|2213|5620",
       61: "4410|4450|4520|442R|7220", 62: "4210|4220", 71: "5221|5229|5230|524A|5243|5310",
       81: "8100", 82: "5610|5412|5415", 83: "8100|7210", 84: "7130|711A|5120", 85: "3230|5110",
       86: "6210|622H|6230", 87: "6100", 88: "5412|5411|6240|8100", 91: "GOV", 92: "GOV"}


# Where one sub-industry carries most of a BEA industry's R&D (bea_tech_intensity.py, R&D by type of performer),
# workers outside that sub-industry go to a pseudo-industry "<code>X" whose R&D excludes it. OWN lists the PSID codes
# of the R&D-performing sub-industry, which keep the BEA industry's own values.
OWN = {"5110": {("census2000", 649), ("census2012", 6490)},                                    # software publishers
       "5412": {("census1970", 729), ("census2000", 746), ("census2012", 7460)},              # scientific R&D services
       "3250": {("census1970", 357), ("census2000", 219), ("census2012", 2190)},              # pharmaceuticals
       "336O": {("census1970", 227), ("census2000", 358), ("census2000", 359), ("census2012", 3580),
                ("census2012", 3590)},                                                         # aircraft, aerospace
       "6100": {("census1970", 858), ("census2000", 787), ("census2012", 7870)}}              # colleges, universities


def census_rows(xls):
    x = pd.read_excel(xls, header=None, dtype=str).fillna("")
    start = x.index[x[0].str.strip() == "1990 Census"][0] + 1
    rows = []
    for _, r in x.iloc[start:].iterrows():
        for vint, code, naics in (("census2000", r[2].strip(), r[4].strip()), ("census2012", r[11].strip(), r[10].strip())):
            title = (r[3] if vint == "census2000" else r[12]).strip()
            code = re.sub(r"\D", "", code)
            if not code or not naics or not title or len(code) != (3 if vint == "census2000" else 4):
                continue    # footnote rows ('**' NAICS detail lines) have no title
            for b, w in naics_to_bea(naics).items():
                rows.append(dict(vintage=vint, code=int(code), naics=naics, bea_code=b, weight=w, title=title))
    df = pd.DataFrame(rows)
    # Federal Reserve banks (NAICS 521) are listed inside 'banking': keep the bank's own industry
    many = df.groupby(["vintage", "code"]).bea_code.transform("size") > 1
    df = df[~(many & df.bea_code.eq("5210"))]
    # a code listed on several rows: combine and renormalize
    df = df.groupby(["vintage", "code", "bea_code"], as_index=False).agg(weight=("weight", "sum"), naics=("naics", "first"),
                                                                       title=("title", "first"))
    df["weight"] = df.weight / df.groupby(["vintage", "code"]).weight.transform("sum")
    return df


def main():
    c = census_rows(sys.argv[1])
    r70 = []
    for vint, table in (("census1970", T1970), ("psid_2d", T2D)):
        for code, s in table.items():
            bs = s.split("|")
            for b in bs:
                r70.append(dict(vintage=vint, code=code, naics="", bea_code=b, weight=1 / len(bs), title=""))
    out = pd.concat([pd.DataFrame(r70), c], ignore_index=True)
    split = out.bea_code.isin(list(OWN)) & ~pd.Series([(v, c) in OWN.get(b, ()) for v, c, b in
                                                        zip(out.vintage, out.code, out.bea_code)], index=out.index)
    out.loc[split, "bea_code"] = out.loc[split, "bea_code"] + "X"
    out["bea_title"] = out.bea_code.map(BEA)
    assert out.bea_title.notna().all(), out[out.bea_title.isna()]
    out["weight"] = out.weight.round(4)
    out = out.sort_values(["vintage", "code", "bea_code"])
    out[["vintage", "code", "title", "naics", "bea_code", "bea_title", "weight"]].to_csv(OUT, index=False)
    print(out.groupby("vintage").agg(codes=("code", "nunique"), rows=("code", "size")))
    multi = out.groupby(["vintage", "code"]).size()
    print("codes split over >1 BEA industry:", (multi > 1).groupby(level=0).sum().to_dict())


if __name__ == "__main__":
    main()
