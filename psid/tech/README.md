# Technology and R&D intensity by industry

`bea_tech_intensity.csv`: one row per BEA industry (74 private industries, 2017 NAICS basis) and year, 1947-2025, built by `psid/scripts/bea_tech_intensity.py` from BEA's detailed fixed-asset tables (investment and current-cost net stock of private nonresidential fixed assets by industry and asset type; files `detailnonres_inv1.xlsx`, `detailnonres_stk1.xlsx`, release of 30 Sep 2026), plus gross output by industry from BEA's underlying GDP-by-industry tables (`UGdpByInd.zip`, `GrossOutput.xlsx`, sheet UGO205-A, 1997-2025, data published 30 Sep 2026) and, for 1963-1996, from the BEA-BLS integrated industry-level production account research data (`KLEMS-Research-Tables-Underlying-Data_0.xlsx`, 1947-2016, pulled Oct 2020).

| Column | Definition |
|---|---|
| `rd_stock_share` | R&D net stock / total net stock (equipment + structures + intellectual property products). Main measure: smooth, and comparable over the whole period. |
| `rd_inv_share` | R&D investment / total investment, same year. |
| `ict_stock_share`, `ict_inv_share` | Information and communication technology capital: computers and peripherals (EP1A-EP1H), communications equipment (EP20) and software (ENS1-ENS3), as a share of the total. |
| `sw_inv_share` | Software investment / total investment. |
| `rd_go` | R&D over sales: R&D investment / gross output, same year, 1963-2025 (blank before 1963). |
| `sw_go` | Software over sales: software investment (ENS1-ENS3) / gross output, same year, 1963-2025. Same gross output, years and handling of shared gross-output lines as `rd_go`. This is the "software/sales" measure of the AI change report (which shows it in percentage points, i.e. `sw_go` x 100). |
| `rd_inv`, `ict_inv`, `sw_inv`, `tot_inv`, `rd_stock`, `ict_stock`, `tot_stock`, `go` | The dollar amounts (millions, current dollars); `go` = gross output. |
| `rd_go_num`, `sw_go_num`, `go_den`, `go_group` | The parts of `rd_go` and `sw_go` (`rd_go` = `rd_go_num` / `go_den`, `sw_go` = `sw_go_num` / `go_den`) and the gross-output line they come from. Usually `rd_go_num` = `rd_inv`, `sw_go_num` = `sw_inv` and `go_den` = `go`. Where industries share a gross-output line (`go_group` 2212+2213 or 5210+5221+5223+5229) they are the group's totals and `go` is blank. `5110X` shows `go_group` 3230 (printing proxy). |

**R&D over sales (`rd_go`).** Gross output is BEA's closest measure of sales (sales plus inventory change; for wholesale and retail trade it is the trade margin, so trade ratios are relative to margins, not to sales). It is domestic production only, so ratios for industries whose firms sell a lot from abroad (computers and electronics, 26% in 2022) are higher than company R&D-to-sales ratios. BEA publishes gross output by detailed NAICS industry only from 1997 (the BEA API has the same range). For 1963-1996, each industry's 1997 gross output is moved back with the growth of the BEA-BLS KLEMS research industry that contains it (61 private industries, NAICS basis; `KLEMS_IND` in the script). The two sources agree by construction in 1997. Where several fixed-asset industries share a KLEMS industry, they keep their 1997 shares of its output before 1997: utilities, wholesale (durable vs nondurable), retail (4 industries), insurance (carriers vs agencies), food vs beverages and tobacco, medical equipment vs other miscellaneous manufacturing, hospitals vs nursing homes, and the X pseudo-industries (pharmaceuticals within chemicals, aerospace within other transportation equipment, R&D services within professional services). Pharmaceuticals' share of chemicals output grew over the period, so 3250X before 1997 is the least reliable; real estate's 1997 share excluding owner-occupied housing is also held fixed. BEA calls the KLEMS research data experimental. The 1947-1963 KLEMS sheet has only 44 industries, so 1947-1962 is left blank (the panel starts in 1967). Mapping notes (`GO_LINES` in the script):
- Where BEA's gross output table combines fixed-asset industries, each gets the combined ratio and a blank `go`: natural gas distribution with water and sewage (2212, 2213), and the Federal Reserve with credit intermediation (5210, 5221, 5223, 5229).
- Wholesale "electronic markets and agents and brokers" is split between durable (4210) and nondurable (4220) goods in proportion to their merchant wholesalers' output; customs duties are left out.
- Real estate (5310) excludes owner-occupied housing; other services (8100) excludes private households.
- The X pseudo-industries use the matching output: 3250X chemicals minus pharmaceuticals, 336OX all other transportation equipment, 5412X professional services minus scientific R&D services. 6100X uses all educational services (its R&D is 0 anyway); 5110X uses printing's values like its other measures.
- `rd_go` and the fixed-asset shares answer different questions: `rd_go` is how much an industry spends on R&D relative to what it sells in a year, `rd_stock_share` how much of its capital is R&D. They rank industries similarly (computers and electronics, pharmaceuticals, publishing incl. software and aerospace at the top).

**Input checks.** The script stops rather than computing a ratio from incomplete inputs: each fixed-asset file must be a full industry x asset grid (74 x 99 in the 2025 release) with a numeric value in every year; the totals (EQ00, ST00, IP00), all ICT asset types and exactly the 17 R&D asset types that R&D intensity sums (RD11-RDOM; a missing or new one stops the script) must be present; every gross-output line used, and every KLEMS industry used for 1963-1996, must have a value. So a zero in the file is BEA's own zero (no R&D recorded for that industry and year), never a missing input. Rerunning with these checks on 2026-12-08 reproduced the file exactly (again with the full R&D-set check).

**Caveats**
- BEA says the industry-by-asset detail is of lower quality than its published aggregates; some cells follow judgmental trends. Several service industries have identical R&D shares (e.g. all retail industries in 1990), a sign that R&D is allocated proportionally there. Differences between manufacturing industries, information, and professional services are the informative part.
- Private industries only. Government (public administration, postal service) and private households have no value (`bea_code` GOV or HH). Education and hospitals use the private-industry values for all workers, public or private.
- Small industries with shrinking output get high `rd_go` (apparel 4.4% in 2022). Transportation `rd_go` jumps in 1997 and falls to near 0 by 2010, and most services are near 0 before the 1980s; both come from BEA's allocation of R&D to those industries (the numerator), not from the output splice.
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
| `tech_intensity_bea.csv` | `bea_code`, `year` (74 BEA industries, the X pseudo-industries and the 55 mixed `M..` pseudo-industries). Also carries the dollar components of every ratio (`rd_inv` / `tot_inv`, `rd_stock` / `tot_stock`, `ict_inv`, `ict_stock`, `sw_inv`, `rd_go_num` / `go_den`, `sw_go_num`, `go`). |
| `tech_intensity_23.csv` | `industry_code23`, `year` |
| `tech_intensity_16.csv` | `industry_code`, `year` |

All three files carry `rd_go` (R&D/sales, the tech-risk report's main measure) and `sw_go` (software/sales, the AI change report's measure) next to the capital shares. A 23- or 16-group value is the weighted mean of its BEA industries' values. Weights are PSID employed heads' and spouses' person weights across BEA industries within the group, pooled over all years and held fixed, so a group's series moves only when its industries' intensities move, not when the PSID worker mix shifts. The 23 and 16 files carry only the ratios: a group value is an average of ratios, so summed dollars would not reproduce it. `n_bea` and `top_bea` give the number of BEA industries in the group and the largest. Government, armed forces and private households have no value.

`crosswalks/industry_bea_to_groups.csv` lists every BEA industry x 23 group (with its 16 group) pair seen in PSID, with `share_of_bea` (of the BEA industry's PSID workers, the share in that group), `share_of_23` and `share_of_16` (the weights above, from the same worker rows as the 23 and 16 files). Rows with a blank `code23` are workers whose source code straddles two 23 groups (PSID 2-digit 83, 86, 88; 1970 code 499): they count in their 16 group but in no 23 group (0.03% of the weight). BEA's NAICS industries do not nest in the 1990-basis groups: 60 of 78 map to a single 23 group and 71 have 90% or more in one; the rest straddle groups because NAICS moved activities (publishing between manufacturing and information, logging from manufacturing to forestry, restaurants from retail to food services, and so on).

## Matching to PSID (`crosswalks/industry_to_bea.csv`, `scripts/industry_to_bea.py`)
- Census 2000 and 2012 codes go to BEA industries through the NAICS codes the Census crosswalk lists for each category.
- 1970 Census codes (surveys 1968-2001) are mapped by hand from their titles (`T1970` in the script).
- PSID 2-digit codes (1971-1980 fallback) are coarse and usually span several BEA industries.
- A code that spans several BEA industries (e.g. "not specified manufacturing", 1970 "printing, publishing and allied industries", the 2-digit codes) gets equal weights. In the panel it becomes a mixed pseudo-industry (`bea_code` such as `M70-717`, `bea_split` = 1; `scripts/bea_mix.py`, list with weights in `crosswalks/bea_mix.csv`), and `tech_intensity_bea.csv` carries its weighted-mean intensity in every year (missing if any member is missing; no dollar components, since a mean of ratios is not a ratio of sums). 55 codes are mixed; they cover 6.4% of panel rows with a BEA code (6.5% of the tech-risk sample of men). Before 2026-12-08 the panel took one member instead, with ties broken arbitrarily, so the same code could get different BEA industries in different rows.
- In the worker panel, intensity is matched on the earnings `year`. Industry describes the job at the interview (year + 1), so lag or lead as the analysis needs.
