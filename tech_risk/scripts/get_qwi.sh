#!/bin/sh
# Download one state's public QWI file (sex by age, statewide, 4-digit NAICS, private) and keep the columns
# ai_lehd.py uses, all ages only. Usage: get_qwi.sh <state> <outdir>
# All states: for s in ak al ... wy; do ...; done  (51 incl. dc; about 10 minutes with xargs -P 10)
s=$1; out=${2:-/tmp/lehd/f}
mkdir -p "$out"
f=qwi_${s}_sa_f_gs_n4_op_u.csv.gz
for i in 1 2 3; do curl -s -m 900 -o "$out/$s.gz" "https://lehd.ces.census.gov/data/qwi/latest_release/$s/$f" && gzip -t "$out/$s.gz" && break; sleep 5; done
# geography,industry,sex,agegrp(9),year,quarter,Emp,EmpEnd,EmpS,HirN,Sep,SepBeg,HirNS,SepS,FrmJbLs,EarnS,EarnHirNS,EarnSepS
zcat "$out/$s.gz" | awk -F, 'NR==1 || $9=="A00"{print $4","$6","$8","$15","$16","$18","$19","$20","$24","$26","$28","$34","$35","$39","$44","$47","$48}' > "$out/$s.csv" && rm "$out/$s.gz"
echo done $s $(wc -l < "$out/$s.csv")
