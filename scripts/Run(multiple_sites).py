#!/usr/bin/env python

import MultiSitesandModelBufkitMBG_PTYPE

models = ["gfs", "rap", "rapx", "hrrr", "hrrrx", "rrfs"]

sites = [
    "ord", "mdw", "rfd", "dpa", "arr", "vpz", "pnt", "cgx", "gyy", "3ck",
    "ugn", "c09", "dkb", "rpj", "sqi", "ikk", "lot", "vys", "p#23b", "paxt"
]

for siteb in models:
    for sitea in sites:
        print(f"{sitea.upper()} {siteb.upper()}")
        try:
            MultiSitesandModelBufkitMBG_PTYPE.Execute(sitea, siteb)
        except Exception as e:
            print(f"  -> Skipped {sitea.upper()} ({siteb.upper()}): {e}")

print("All Done!")
