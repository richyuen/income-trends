# Technology and R&D intensity by industry

`bea_tech_intensity.csv`: one row per BEA industry (74 private industries, 2017 NAICS basis) and year, 1947-2025, built by `psid/scripts/bea_tech_intensity.py` from BEA's detailed fixed-asset tables (investment and current-cost net stock of private nonresidential fixed assets by industry and asset type; files `detailnonres_inv1.xlsx`, `detailnonres_stk1.xlsx`, release of 30 Sep 2026).

| Column | Definition |
|---|---|
| `rd_stock_share` | R&D net stock / total net stock (equipment + structures + intellectual property products). Main measure: smooth, and comparable over the whole period. |
| `rd_inv_share` | R&D investment / total investment, same year. |
| `ict_stock_share`, `ict_inv_share` | Information and communication technology capital: computers and peripherals (EP1A-EP1H), communications equipment (EP20) and software (ENS1-ENS3), as a share of the total. |
| `sw_inv_share` | Software investment / total investment. |
| `rd_inv`, `ict_inv`, `sw_inv`, `tot_inv`, `rd_stock`, `ict_stock`, `tot_stock` | The dollar amounts (millions, current dollars). |

**Why shares of fixed assets, not R&D / value added:** the fixed-asset tables give every industry and year since 1947 on one NAICS basis. BEA's value added by detailed industry starts in 1997 (earlier years are on the SIC basis) and uses slightly different industry groupings, so R&D / value added would only cover the second half of the panel. It can be added for 1997+ as a check.

**Caveats**
- BEA says the industry-by-asset detail is of lower quality than its published aggregates; some cells follow judgmental trends. Several service industries have identical R&D shares (e.g. all retail industries in 1990), a sign that R&D is allocated proportionally there. Differences between manufacturing industries, information, and professional services are the informative part.
- Private industries only. Government (public administration, postal service) and private households have no value (`bea_code` GOV or HH). Education and hospitals use the private-industry values for all workers, public or private.
- Shares are nominal ratios (current-cost stocks), so relative price changes of computers and software move the ICT shares.

## Sub-industries that carry an industry's R&D (pseudo-industries ending in X)
BEA records R&D by type of performer, which shows when one sub-industry carries most of a BEA industry's R&D. Workers outside that sub-industry would otherwise get its intensity, so they go to a pseudo-industry with that R&D type removed from numerator and denominator (`EXCL` in `bea_tech_intensity.py`, `OWN` in `industry_to_bea.py`):

| BEA industry | R&D carried by (share of the industry's R&D, 2022) | Other workers get | R&D stock share 2022: full / X |
|---|---|---|---|
| 5110 Publishing | software publishers (85%) | `5110X`: printing industry (3230) values as proxy, all measures | 47.6% / 7.9% |
| 3250 Chemicals | pharmaceuticals (92%) | `3250X`: excludes pharmaceutical R&D (RD11) | 62.2% / 11.2% |
| 336O Other transportation equipment | aerospace (85%) | `336OX`: excludes aerospace R&D (RD32) | 29.5% / 5.9% |
| 5412 Professional and technical services | scientific R&D services (24%) | `5412X`: excludes R&D-services R&D (RD70) | 38.5% / 32.2% |
| 6100 Educational services | colleges and universities (all) | `6100X`: excludes university R&D (RD91), so 0 | 4.1% / 0% |
| 8100 Other services | nonprofit research institutions (75%) | everyone: 8100 excludes RD92 | 6.3% / 1.7% |

The sub-industry's own workers (software publishers, pharmaceutical, aircraft and aerospace, scientific R&D services, colleges and universities, identified by their 1970/2000/2012 Census codes) keep the full BEA values. PSID 2-digit codes (1971-1980 fallback) cannot identify them and all get the X values. The X values remove the sub-industry's R&D but not the rest of its capital from the denominator, so they are slightly low. Computer and electronic products (3340) also mixes R&D types (semiconductors 54%, communications equipment 17%, computers, instruments), but every part is R&D-intensive, so it is not split.

## Files to merge with the worker panel (`scripts/tech_by_group.py`)
The panel carries only the keys; the measures live here, one file per level, earnings years 1967-2022:
| File | Key |
|---|---|
| `tech_intensity_bea.csv` | `bea_code`, `year` (74 BEA industries) |
| `tech_intensity_23.csv` | `industry_code23`, `year` |
| `tech_intensity_16.csv` | `industry_code`, `year` |

A 23- or 16-group value is the weighted mean of its BEA industries' values. Weights are PSID employed heads' and spouses' person weights across BEA industries within the group, pooled over all years and held fixed, so a group's series moves only when its industries' intensities move, not when the PSID worker mix shifts. `n_bea` and `top_bea` give the number of BEA industries in the group and the largest. Government, armed forces and private households have no value.

`crosswalks/industry_bea_to_groups.csv` lists every BEA industry x 23 group (with its 16 group) pair seen in PSID, with `share_of_bea` (of the BEA industry's PSID workers, the share in that group), `share_of_23` and `share_of_16` (the weights above). BEA's NAICS industries do not nest in the 1990-basis groups: 54 of 73 map to a single 23 group and 66 have 90% or more in one; the rest straddle groups because NAICS moved activities (publishing between manufacturing and information, logging from manufacturing to forestry, restaurants from retail to food services, and so on).

## Matching to PSID (`crosswalks/industry_to_bea.csv`, `scripts/industry_to_bea.py`)
- Census 2000 and 2012 codes go to BEA industries through the NAICS codes the Census crosswalk lists for each category.
- 1970 Census codes (surveys 1968-2001) are mapped by hand from their titles (`T1970` in the script).
- PSID 2-digit codes (1971-1980 fallback) are coarse and usually span several BEA industries.
- A code that spans several BEA industries (e.g. "not specified manufacturing", 1970 "printing, publishing and allied industries", the 2-digit codes) gets equal weights; the panel then carries the weighted mean of their intensities and flags it with `bea_split` = 1.
- In the worker panel, intensity is matched on the earnings `year`. Industry describes the job at the interview (year + 1), so lag or lead as the analysis needs.
