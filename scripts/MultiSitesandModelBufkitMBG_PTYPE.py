#!/usr/bin/env python

from datetime import datetime, timedelta, timezone
import io
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
from numpy import *
import numpy
import sys
import matplotlib.pyplot as plt
import matplotlib.colors as col
import matplotlib.cm as cm
import BUFKITMBGcodeforLoop
from wetbulb import wetbulb
from ProbIceStuffForSoundings import ProbIceStuffForSoundings

# Only enforce extended cycles when 'rapx' or 'hrrrx' is requested
EXTENDED_CYCLES = {
    "hrrrx": {0, 6, 12, 18},
    "rapx": {3, 9, 15, 21},
}

def find_word_line_number(lines, target_word):
    for line_number, line in enumerate(lines, start=1):
        if target_word in line:
            return line_number
    return None

def extract_run_datetime(lines):
    """
    Parses the model initialization timestamp (YYMMDD/HHMM) from the Bufkit header.
    Returns a timezone-aware UTC datetime object, or None if not found.
    """
    for line in lines[:50]:
        if "TIME =" in line or "STIM =" in line:
            match = re.search(r"(\d{6})/(\d{4})", line)
            if match:
                yymmdd, hhmm = match.groups()
                try:
                    return datetime.strptime(f"20{yymmdd}{hhmm}", "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
    return None

def download_url(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as response:
            content = response.read().decode("utf-8", errors="ignore")
            if len(content) > 500:
                return content.splitlines(keepends=True)
    except Exception:
        return None
    return None

def fetch_bufkit_from_warehouse(sitea, siteb):
    """
    Fetches Bufkit files from the IEM Bufkit Warehouse:
    - Standard models ('gfs', 'rap', 'hrrr', 'nam', etc.): grabs the latest file
      directly from https://meteor.geol.iastate.edu/data/bufkit/{model}/.
    - Extended models ('rapx', 'hrrrx'): checks cycle-hour URLs on meteor.geol.iastate.edu
      and mtarchive for the latest 6-hourly extended run (00/06/12/18Z for HRRR,
      03/09/15/21Z for RAP), falling back to the live file if needed so it never skips.
    """
    sitea_raw = sitea.lower().strip()
    siteb_clean = siteb.lower().strip()
    sitea_encoded = urllib.parse.quote(sitea_raw, safe="")

    warehouse_model = siteb_clean[:-1] if siteb_clean in ("rapx", "hrrrx") else siteb_clean

    site_candidates = []
    if len(sitea_raw) == 3 and sitea_raw.isalnum() and not sitea_raw[0].isdigit():
        site_candidates.append(f"k{sitea_encoded}")
    site_candidates.append(sitea_encoded)
    if f"k{sitea_encoded}" not in site_candidates:
        site_candidates.append(f"k{sitea_encoded}")

    if warehouse_model == "gfs":
        prefixes = ["gfs3"]
        model_dirs = ["gfs"]
    elif warehouse_model == "nam3km":
        prefixes = ["nam3km", "nam4km"]
        model_dirs = ["namnest", "nam"]
    else:
        prefixes = [warehouse_model]
        model_dirs = [warehouse_model]

    live_base = "https://meteor.geol.iastate.edu/data/bufkit"
    archive_base = "https://mtarchive.geol.iastate.edu"

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    valid_hours = EXTENDED_CYCLES.get(siteb_clean, None)

    # 1. For standard models (gfs, rap, hrrr, nam, nam3km, rrfs), grab directly from meteor.geol.iastate.edu
    if valid_hours is None:
        for m_dir in model_dirs:
            for pref in prefixes:
                for s_cand in site_candidates:
                    fname = f"{pref}_{s_cand}.buf"
                    lines = download_url(f"{live_base}/{m_dir}/{fname}")
                    if lines:
                        return lines

    # 2. For extended models (rapx, hrrrx), search recent 6-hour synoptic cycles for a >25 hr file
    for offset in range(25):
        candidate_dt = now_utc - timedelta(hours=offset)
        if valid_hours is not None and candidate_dt.hour not in valid_hours:
            continue

        hh = f"{candidate_dt.hour:02d}"
        yyyy = f"{candidate_dt.year:04d}"
        mm = f"{candidate_dt.month:02d}"
        dd = f"{candidate_dt.day:02d}"

        for m_dir in model_dirs:
            for pref in prefixes:
                for s_cand in site_candidates:
                    fname = f"{pref}_{s_cand}.buf"
                    urls_to_try = [
                        f"{live_base}/{m_dir}/{hh}/{fname}",
                        f"{live_base}/{m_dir}/{pref}_{hh}_{s_cand}.buf",
                        f"{archive_base}/{yyyy}/{mm}/{dd}/bufkit/{hh}/{m_dir}/{fname}",
                        f"{live_base}/{m_dir}/{fname}",
                    ]
                    for url in urls_to_try:
                        lines = download_url(url)
                        if lines:
                            run_dt = extract_run_datetime(lines)
                            if run_dt and (now_utc - run_dt) > timedelta(hours=30):
                                continue
                            # Accept if it's an extended run (>25 time steps) OR if it's from the matching synoptic cycle
                            time_count = sum(1 for ln in lines if "TIME =" in ln)
                            if valid_hours is None or time_count >= 25 or (run_dt and run_dt.hour in valid_hours):
                                return lines

    # 3. Final safety fallback: return whatever is currently at meteor.geol.iastate.edu/data/bufkit/{model}/
    for m_dir in model_dirs:
        for pref in prefixes:
            for s_cand in site_candidates:
                fname = f"{pref}_{s_cand}.buf"
                lines = download_url(f"{live_base}/{m_dir}/{fname}")
                if lines:
                    return lines

    raise FileNotFoundError(f"Could not find Bufkit file for site '{sitea}' and model '{siteb}' in the warehouse.")


def Execute(sitea, siteb):
    if siteb == "gfs":
        word_to_find = 'EVAP'
    else:
        word_to_find = 'WTNS'

    bufkit_lines = fetch_bufkit_from_warehouse(sitea, siteb)
    result = find_word_line_number(bufkit_lines, word_to_find)

    if result is None:
        raise ValueError(f"Marker '{word_to_find}' not found in Bufkit data for {sitea} ({siteb}).")

    if siteb == "gfs":
        lastperiod = 84
    elif siteb == "nam":
        lastperiod = 84
    elif siteb == "nam3km":
        lastperiod = 60
    elif siteb == "rrfs":
        lastperiod = 51        
    elif siteb == "rap":
        if result > 2470:
            lastperiod = 40
        else:
            lastperiod = 20
    elif siteb == "rapx":
        lastperiod = 40           
    elif siteb == "hrrr":
        if result > 2140:
            lastperiod = 40
        else:
            lastperiod = 18
    elif siteb == "hrrrx":
        lastperiod = 40   
    else:
        lastperiod = 40

    #*********READING IN PROFILES FROM TEXT FILE*******************
    input = io.StringIO("".join(bufkit_lines))

    #*******SETTING CONSTANTS*************************
    a = 0
    b = 0
    c = 0
    d = 0
    e = 0
    f = 0
    g = 0
    h = 0
    s = 0
    t = 0
    u = 0
    z = 0
    end = 0
    flev = 0
    flevL = 0
    ProbIceAve = []
    ProbIceReturn = []
    TotalPEnergyA = []
    TotalNEnergyA = []
    TWa = []
    DTKa = []
    TKa = []
    Ha = []
    PPAa = []
    TIMEa = []
    Precipa = []
    WindSpeeda = []
    top = 10000             
    top2 = 10000
    top3a = 10000
    bottomPrecip = 100000
    topPrecip = 100000
    bottom = 100000 
    bottom3a = 100000
    Precip1 = []
    Precip = []
    Precip2 = []
    PPA1 = []
    TK1 = []
    H1 = []
    DTK1 = []
    RH1 = []
    TW = []
    PPA = []
    RH = []
    H = []
    TK = []
    DTK = []
    TIME = []
    TIME1 = []
    TIME2 = []
    periods = 0
    periods1 = 0
    ID = []
    ID1 = []
    SFCT = []
    SFCTd = []
    SFCwb = []
    SFCT1 = []
    SFCTd1 = []
    Uwind1 = []
    Vwind1 = []
    WindSpeed = []
    WindSpeed1 = []
    SFCP1 = []
    SFCP = []
    SFCRH1 = []
    SFCTw1 = []
    TotalPrecip = 0
    TotalFZRA_amounts = 0
    TotalSN_amounts = 0
    TotalPL_amounts = 0

#    for i, line in enumerate(input): 
#        if i < result: 
#            if 'TIME' in line:
#                parts = [str(x) for x in line.split() if x]
#                if len(parts) == 9:
#                    ID1.append(parts[2])
#                    TIME1.append(parts[8])


    for i, line in enumerate(input): 
            if i < result: 
                if 'TIME =' in line:
                    m_time = re.search(r"TIME\s*=\s*(\d{6}/\d{4})", line)
                    m_stid = re.search(r"STID\s*=\s*(\S+)", line)
                    if m_time:
                        ID1.append(m_stid.group(1) if m_stid else sitea.upper())
                        TIME1.append(m_time.group(1))

            
            if ('/' not in line) and ('TD2M' not in line) and ('VSTM' not in line) and ('WXTR' not in line) and ('VWND' not in line) and ('C01M' not in line) and ('STN' not in line) and ('SNPARM' not in line) and ('STNPRM' not in line) and ('STID' not in line) and ('SLAT' not in line) and ('STIM' not in line) and ('SHOW' not in line) and ('LCLP' not in line) and ('LCLT' not in line) and ('BRCH' not in line) and ('PRES' not in line) and ('HGHT' not in line):
                parts = [float(x) for x in line.split() if x]
                if len(parts) == 8:
                    PPA1.append(parts[0] * 100)
                    TK1.append(parts[1] + 273.15)
                    DTK1.append(parts[3] + 273.15)
                if len(parts) == 1:
                    H1.append(parts[0])
                elif len(parts) == 2:
                    H1.append(parts[1])

        elif siteb == "gfs" and i >= result + 3:
            s = result + 3 + (i - result - 3) * 4
            b = s - 6
            f = b - 3
            a = s - 3

            if i == s or t > 0: 
                if t == 0 or t == 4 * u: 
                    parts = [str(x) for x in line.split() if x]
                    if len(parts) == 8:
                        SFCP1.append(parts[3])  
                        Precip1.append(parts[7])
                        u = u + 1
                t = t + 1

            if i == a or c > 0: 
                if c == 0 or c == 4 * z: 
                    parts = [float(x) for x in line.split() if x]
                    if len(parts) == 6:
                        Uwind1.append(parts[5] ** 2)
                        z = z + 1
                c = c + 1

            if i == b or d > 0: 
                if d == 0 or d == 4 * e: 
                    parts = [float(x) for x in line.split() if x]
                    if len(parts) == 6:
                        Vwind1.append(parts[0] ** 2)
                        SFCT1.append(parts[1])
                        e = e + 1 
                d = d + 1

            if i == f or g > 0: 
                if g == 0 or g == 4 * h: 
                    parts = [float(x) for x in line.split() if x]
                    if len(parts) == 3:
                        SFCTd1.append(parts[2])
                        h = h + 1 
                g = g + 1

        elif siteb != "gfs" and i >= result + 5:
            s = result + 5 + (i - result - 5) * 6
            b = s - 10
            f = b - 15
            a = s - 5

            if i == s or t > 0: 
                if t == 0 or t == 6 * u: 
                    parts = [str(x) for x in line.split() if x]
                    if len(parts) == 8:
                        SFCP1.append(parts[3])  
                        u = u + 1
                t = t + 1

            if i == a or c > 0: 
                if c == 0 or c == 6 * z: 
                    parts = [float(x) for x in line.split() if x]
                    if len(parts) == 6:
                        Precip1.append(parts[0])
                        z = z + 1
                c = c + 1

            if i == b or d > 0: 
                if d == 0 or d == 6 * e: 
                    parts = [float(x) for x in line.split() if x]
                    if len(parts) == 6:
                        Uwind1.append(parts[1] ** 2)
                        Vwind1.append(parts[2] ** 2)
                        SFCT1.append(parts[5])
                        e = e + 1
                d = d + 1

            if i == f or g > 0:
                if g == 0 or g == 6 * h: 
                    parts = [float(x) for x in line.split() if x]
                    if len(parts) == 1:
                        SFCTd1.append(parts[0])
                        h = h + 1
                g = g + 1

    Precip1 = [float32(item) for item in Precip1]
    Precip1 = [x / 25.4 for x in Precip1]
    SFCP1 = [float(item) for item in SFCP1]

    for K in range(len(Uwind1)):
        WindSpeed1.append((sqrt(Uwind1[K] + Vwind1[K])) * 1.944)

    for K in range(len(SFCT1)):
        SFCRH1.append(float(100 * (exp((17.625 * (SFCTd1[K])) / (243.04 + (SFCTd1[K]))) / exp((17.625 * (SFCT1[K])) / (243.04 + (SFCT1[K]))))))  
        SFCTw1.append(float(wetbulb.WetBulb(SFCT1[K], SFCRH1[K], SFCP1[K])))

    for K in range(len(DTK1)):
        RH1.append(float(100 * (exp((17.625 * (DTK1[K] - 273.15)) / (243.04 + (DTK1[K] - 273.15))) / exp((17.625 * (TK1[K] - 273.15)) / (243.04 + (TK1[K] - 273.15))))))
    
    if siteb in ("rapx", "hrrrx"):
        lastperiod = min(48, len(TIME1) - 1)
    else:
        lastperiod = min(lastperiod, len(TIME1) - 1)

    if not TIME1:
            raise ValueError(f"No valid TIME blocks parsed from Bufkit file for {sitea} ({siteb}).")
    
        levels_per_period = len(DTK1) // len(TIME1)
        if siteb in ("rapx", "hrrrx"):
            lastperiod = min(48, len(TIME1) - 1)
        else:
            lastperiod = min(lastperiod, len(TIME1) - 1)
        
  #  while periods <= lastperiod:
  #      for K in range(len(DTK1)):
  #          if siteb == "gfs":
  #              multiplier = 62
  #          elif siteb == "rrfs":
  #              multiplier = 65               
  #          elif siteb == "nam" or siteb == "nam3km" or siteb == "hrwnmm":
  #              multiplier = 60
  #          else:
  #              multiplier = 50
  #          
  #          if K == periods * multiplier:
  #              top = (periods * multiplier) + multiplier
  #              bottom = (periods * multiplier)
  #          PPA = PPA1[bottom:top]
  #          TK = TK1[bottom:top]
  #          DTK = DTK1[bottom:top]
  #          H = H1[bottom:top]
  #          RH = RH1[bottom:top]

    while periods <= lastperiod:
        multiplier = levels_per_period
        bottom = periods * multiplier
        top = bottom + multiplier
        PPA = PPA1[bottom:top]
        TK = TK1[bottom:top]
        DTK = DTK1[bottom:top]
        H = H1[bottom:top]
        RH = RH1[bottom:top]
                
        for S in range(len(RH)):
            if RH[S] <= 100:
                top2 = S - 2
        for T in range(len(TIME1)):
            if T == periods:
                top3a = periods + 1
                bottom3a = periods
        for P in range(len(Precip1)):
            if P == periods:
                topPrecip = periods + 1
                bottomPrecip = periods      

        Precip = Precip1[bottomPrecip:topPrecip]
        WindSpeed = WindSpeed1[bottomPrecip:topPrecip]
        SFCTw = SFCTw1[bottomPrecip:topPrecip]
        PPA = PPA[:top2]
        TK = TK[:top2]
        DTK = DTK[:top2]
        H = H[:top2]
        RH = RH[:top2]
        TIME = TIME1[bottom3a:top3a]
        if sitea == "p%23b":
            sitea = "p23b"
     #   if sitea == "p#b":
      #      sitea = "pb"    
        ProbIce, TotalPEnergy, TotalNEnergy, PPA, TK, DTK, H, TW, TIME = BUFKITMBGcodeforLoop.ExecuteEnergiesProbIce(PPA, H, DTK, TK, RH, periods, sitea, TIME)
        ProbIceReturn.append(ProbIce)
        PPAa.append(PPA)
        TKa.append(TK)
        DTKa.append(DTK)
        Ha.append(H)
        TWa.append(TW)
        TIMEa.append(TIME)
        Precipa.append(Precip)
        WindSpeeda.append(WindSpeed)  
        TotalPEnergyA.append(TotalPEnergy)
        TotalNEnergyA.append(TotalNEnergy)
        periods += 1
        
    ProbIceReturn = numpy.array(ProbIceReturn)
    TotalPEnergyA = numpy.array(TotalPEnergyA) 
    TotalNEnergyA = numpy.array(TotalNEnergyA)

    for t in range(len(PPAa)):
        if t >= 1 and t < periods - 2:
            ProbIceAve = (ProbIceReturn[t - 1] + ProbIceReturn[t] + ProbIceReturn[t + 1]) / 3
        elif t == 0:
            ProbIceAve = (ProbIceReturn[t] + ProbIceReturn[t + 1]) / 2    
        else:
            ProbIceAve = (ProbIceReturn[t - 1] + ProbIceReturn[t]) / 2
        ProbIceAve = np.where(ProbIceReturn[t] > ProbIceAve, ProbIceReturn[t], ProbIceAve)  
        TotalPEnergy2 = TotalPEnergyA[t]
        TotalNEnergy2 = TotalNEnergyA[t]
        PPA2 = PPAa[t]
        TK2 = TKa[t]
        DTK2 = DTKa[t]
        H2 = Ha[t]
        TW2 = TWa[t]
        TIME2 = TIMEa[t]
        Precip = np.array(Precipa[t], dtype=np.float32)
        WindSpeed = np.array(WindSpeeda[t], dtype=np.float32)
        TotalPrecip, TotalFZRA_amounts, TotalSN_amounts, TotalPL_amounts = BUFKITMBGcodeforLoop.ExecutePtypes(
            ProbIceAve, TotalPEnergy2, TotalNEnergy2, PPA2, H2, DTK2, TK2, TW2, t, ID, TIME2,
            Precip, WindSpeed, sitea, siteb, lastperiod, TotalPrecip, TotalFZRA_amounts,
            TotalSN_amounts, TotalPL_amounts
        )

