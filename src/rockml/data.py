"""The two public databases: extraction, tidy tables, physical constraints, soil features and moment–rotation loops.

FoRCy (slow-cyclic and monotonic tests) and FoRDy (dynamic shaking tests) are published on DataCenterHub under
CC BY-NC-SA 4.0 (see data/README.md). Nothing here ships the data: every function reads the archives you download.
"""
import os
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SENTINELS = [7777, 8888, 9999, "7777", "8888", "9999"]   # database codes: not applicable / not measured / not reported
TH_SOURCES = {"LJD01":    ("TestSeries_LJD01", "Response Time Histories"),
              "MAH":      ("TestSeries_MAH01_MAH03", "Response Time Histories"),
              "SSG":      ("TestSeries_SSG", "Response Time Histories"),
              "P2011SQF": ("TestSeries_P2011SQF", "No P-Delta Effect/"),
              "PWRI":     ("CyclicLoadingExperiment__PWRI", "2D_Response Excel Data Files/"),
              "TRISEE":   ("TestSeries_TRISEE", "Include P Delta/")}
EXTRACT_VERSION = "v2-four-sands"


# ----------------------------------------------------------------------------------------- archives
def find_archives(data_dir):
    """FoRCy = the .zip that contains the DesignSafe archive with the MASTERSHEET; FoRDy = the .tgz bag with *_Par_data.csv."""
    data_dir = Path(data_dir)
    zips, tgzs = sorted(data_dir.glob("*.zip")), sorted(data_dir.glob("*.tgz")) + sorted(data_dir.glob("*.tar.gz"))
    if not zips or not tgzs:
        raise FileNotFoundError(f"Put the FoRCy .zip and the FoRDy .tgz into {data_dir} (see data/README.md)")
    return zips[0], tgzs[0]


def extract_archives(forcy_zip, fordy_tgz, cache):
    """Copy ONLY the needed files out of the two archives (once; later runs skip it).
    FoRCy: the mastersheet (one row per loading packet) + the moment–rotation records of six test series.
    FoRDy: the parameter table (one row per earthquake event)."""
    cache = Path(cache)
    (cache / "forcy" / "th").mkdir(parents=True, exist_ok=True)
    (cache / "fordy").mkdir(parents=True, exist_ok=True)
    marker = cache / "forcy" / f".{EXTRACT_VERSION}"
    if not marker.exists():
        with zipfile.ZipFile(forcy_zip) as outer:
            inner_name = [n for n in outer.namelist() if n.endswith(".zip")][0]      # the download holds a second zip
            with zipfile.ZipFile(outer.open(inner_name)) as inner:
                for n in inner.namelist():
                    base = os.path.basename(n)
                    if "MASTERSHEET" in n and base.endswith(".csv"):
                        dst = cache / "forcy" / "mastersheet.csv"
                    elif (any(a in n and b in n for a, b in TH_SOURCES.values())
                          and base.lower().endswith((".txt", ".xlsx", ".csv")) and "_sum" not in base and "PushOver" not in n):
                        dst = cache / "forcy" / "th" / base
                    else:
                        continue
                    with inner.open(n) as src, open(dst, "wb") as out:
                        out.write(src.read())
        marker.touch()
    if not (cache / "fordy" / "fordy_par_data.csv").exists():
        with tarfile.open(fordy_tgz) as tf:
            for m in tf:
                if m.isfile() and "/datatables/" in m.name and m.name.endswith(".csv"):
                    target = cache / "fordy" / ("fordy_par_data.csv" if m.name.endswith("_Par_data.csv")
                                                else "fordy_par_metadata.csv" if m.name.endswith("_Par_metadata.csv")
                                                else os.path.basename(m.name))
                    with tf.extractfile(m) as src, open(target, "wb") as out:
                        out.write(src.read())
    return cache


# ----------------------------------------------------------------------------------------- tables
def read_tables(cache):
    """Read the FoRCy mastersheet (3 header rows) and the FoRDy table; sentinel codes → NaN.
    Returns forcy, fordy, fnum, dnum, n_sentinels (fnum/dnum: column name → numeric series)."""
    raw = pd.read_csv(Path(cache) / "forcy" / "mastersheet.csv", encoding="latin1", header=None, low_memory=False)
    names = [str(s).strip() for s in raw.iloc[2]]                  # row 2 = column names, row 3 = descriptions
    forcy = raw.iloc[4:].dropna(how="all").reset_index(drop=True)
    forcy.columns = names
    n_sentinels = int(raw.iloc[4:].isin(SENTINELS).sum().sum())
    fordy = pd.read_csv(Path(cache) / "fordy" / "fordy_par_data.csv", low_memory=False)
    fordy = fordy.mask(fordy.isin(SENTINELS))
    fnum = lambda col: pd.to_numeric(forcy[col], errors="coerce").mask(lambda s: s.isin([7777, 8888, 9999]))
    dnum = lambda col: pd.to_numeric(fordy[col], errors="coerce")
    return forcy, fordy, fnum, dnum, n_sentinels


def _facility(site):
    s = str(site).lower()
    return ("UC Davis" if "davis" in s else "NTUA Athens" if "ntua" in s or "athens" in s
            else "ELSA Ispra" if "european" in s or "elsa" in s else "PWRI Tsukuba" if "pwri" in s or "japan" in s or "spesial" in s
            else "UC San Diego" if "san diego" in s else "other")


def _test_type(t):
    t = str(t).lower()
    return "centrifuge" if "centrifuge" in t else "1g large-scale" if "large" in t else "1g small-scale"


def _protocol(p):
    p = str(p).lower()
    return "monotonic" if "monotonic" in p else "slow cyclic, force-controlled" if "force" in p else "slow cyclic, displacement-controlled"


def _clay_flag(num, cols, L, H_cols):
    """True if a layer with a reported undrained strength Su (= clay) starts less than one footing length below the surface."""
    top, flag = pd.Series(0.0, index=L.index), pd.Series(False, index=L.index)
    for k, Hc in enumerate(H_cols, start=1):
        su_cols = [c for c in cols if c.startswith(f"Su_L{k}")]
        su = pd.concat([num(c) for c in su_cols], axis=1).max(axis=1) if su_cols else pd.Series(np.nan, index=L.index)
        flag |= (su > 0) & (top < L)
        top = top + num(Hc).fillna(0)
    return flag


def build_tables(forcy, fordy, fnum, dnum):
    """One tidy table per database with the same variable names (dictionary: data/README.md).
    FoRCy: one row = one loading packet.  FoRDy: one row = one earthquake event."""
    fc = pd.DataFrame({
        "series": forcy["Test Series"].str.strip(), "event": forcy["Event ID"].astype(str).str.strip(),
        "packet": fnum("Packet N"), "site_raw": forcy["Test Site"].str.strip(),
        "protocol_raw": forcy["Loading Protocol Description"].str.strip(), "test_type_raw": forcy["Test Type"].str.strip(),
        "sand": forcy["Mat_L1"].str.strip().str.title(), "Dr": fnum("Dr_L1 [%]"),
        "rho": fnum("Density_L1  [kg/m^3]"), "w": fnum("wc_L1 [%]"),
        "L": fnum("L [m]"), "B": fnum("B [m]"), "D": fnum("Embed't [m]"), "q": fnum("q [kPa]"),
        "FS": fnum("FS_a"), "MVL": fnum("M/VL"), "AcA": fnum("A_c/A"),
        "th_pk": fnum("Pk. Ftg. Rotation [rad]"), "th_cum": fnum("Tot. Cum. Prim. Ftg. Rotation [rad]"),
        "m_max": fnum("Norm. Max. Ftg. Moment"), "sL": fnum("Norm. Cumm. Res. Ftg. Uplift/ Sett. [%]"),
        "th_file": forcy["Foundation Response Time History Data"]})
    fc["AAc"] = 1.0 / fc["AcA"]                      # one load ratio everywhere: A/Ac (FoRCy reports Ac/A)
    fc["w"] = fc["w"].fillna(0.0)                    # dry sands: water content not reported → 0
    fc["DL"] = fc["D"] / fc["L"]
    fc["facility"] = fc["site_raw"].map(_facility)
    fc["test_type"] = fc["test_type_raw"].map(_test_type)
    fc["protocol"] = fc["protocol_raw"].map(_protocol)
    fc["centrifuge"] = (fc["test_type"] == "centrifuge").astype(int)
    # lengths at prototype scale: some centrifuge series are entered at model scale (Length* = 1/N); 1 g tests have N = 1
    fc["N"] = np.where(fc["centrifuge"] == 1, 1.0 / fnum("Length*"), 1.0)
    fc["reported_at"] = forcy["Model or Prot. Data?"].astype(str).str.strip().str.lower()
    to_proto = (fc["centrifuge"] == 1) & (fc["reported_at"] == "model")
    for c in ["L", "B", "D"]:
        fc[c + "_reported"] = fc[c]
        fc.loc[to_proto, c] = fc.loc[to_proto, c] * fc.loc[to_proto, "N"]
    fc["Dr_sd_reported"] = fnum("STDev_Dr_L1 [%]")
    fc["phi_cv_reported"] = fnum("phi_cv_L1 [degrees]")
    fc["settlement_at"] = forcy["Method for determining the residual settlement"].astype(str).str.strip()
    fc["on_clay"] = _clay_flag(fnum, forcy.columns, fc["L_reported"], ["H_L1 [m]", "H_L2 [m]", "H_L3 [m]"])

    fd = pd.DataFrame({
        "series": fordy["Case Name"].str.strip(), "site_raw": fordy["Test Site"].str.strip(),
        "test_type_raw": fordy["Test Type"].str.strip(), "sand": fordy["Mat_L1"].str.strip().str.title(),
        "Dr": dnum("Dr_L1"), "rho": dnum("rho_L1"), "w": dnum("w_L1").fillna(0.0),
        "L": dnum("L"), "D": dnum("D"), "q": dnum("q"), "MVL": dnum("M/(VL)"),
        "AAc": dnum("A/A_ca"), "th_pk": dnum("pkRot"), "th_cum": dnum("ccRot"), "m_max": dnum("maxM"), "sL": dnum("resSet")})
    fd["AcA"] = 1.0 / fd["AAc"]
    fd["DL"] = fd["D"] / fd["L"]
    fd["facility"] = fd["site_raw"].map(_facility)
    fd["test_type"] = fd["test_type_raw"].map(_test_type)
    fd["centrifuge"] = (fd["test_type"] == "centrifuge").astype(int)
    fd["Dr_sd_reported"] = dnum("Dr_stdev_L1")
    fd["on_clay"] = _clay_flag(dnum, fordy.columns, fd["L"], ["H_L1", "H_L2", "H_L3"])   # FoRDy: already prototype scale
    return fc, fd


# ----------------------------------------------------------------------------------------- physical constraints
def audit(df):
    """Flag rows that break a physical constraint: G1 A/Ac < 1, G2 m > 1 on a surface footing (flag only), G5 tilt beyond tipping."""
    flags = pd.DataFrame(index=df.index)
    flags["G1: A/Ac < 1"] = (df["AAc"] < 1) | (df["AcA"] <= 0)
    surface = df["D"].fillna(0) <= 0
    flags["G2: m > 1, surface footing"] = surface & (df["m_max"] > 1.0)
    flags["G5: |θ_pk| > θ_tip"] = df["th_pk"].abs() > np.arctan(1.0 / (2.0 * df["MVL"]))
    return flags


def lineage(fc, fd, fc_flags, fd_flags):
    """Rows kept step by step (every exclusion is a named rule). Returns the table and the kept rows of each database."""
    steps_c = [("as published", pd.Series(True, index=fc.index)),
               ("G1: A/Ac ≥ 1", ~fc_flags.iloc[:, 0]), ("G5: no tilt beyond tipping", ~fc_flags.iloc[:, 2]),
               ("rotation and settlement reported", fc["sL"].notna() & (fc["th_cum"] > 0) & fc["q"].notna()),
               ("footing on sand, not on clay", ~fc["on_clay"])]
    steps_d = [("as published", pd.Series(True, index=fd.index)),
               ("G1: A/Ac ≥ 1", ~fd_flags.iloc[:, 0]), ("G5: no tilt beyond tipping", ~fd_flags.iloc[:, 2]),
               ("rotation and settlement reported", fd["sL"].notna() & (fd["th_cum"] > 0) & fd["AAc"].notna()),
               ("footing on sand, not on clay", ~fd["on_clay"])]
    keep_c, keep_d, rows = pd.Series(True, index=fc.index), pd.Series(True, index=fd.index), []
    for (lab, mc), (_, md_) in zip(steps_c, steps_d):
        keep_c &= mc
        keep_d &= md_
        rows.append({"step": lab, "FoRCy packets": int(keep_c.sum()), "FoRDy events": int(keep_d.sum())})
    return pd.DataFrame(rows).set_index("step"), fc[keep_c].copy(), fd[keep_d].copy()


# ----------------------------------------------------------------------------------------- soil
SOIL = pd.DataFrame({
    "Gs":   {"Nevada Sand": 2.67, "Toyoura Sand": 2.655, "Concrete Sand": 2.63,  "Ticino Sand": 2.69, "Longstone Sand": 2.64},
    "D50":  {"Nevada Sand": 0.17, "Toyoura Sand": 0.17,  "Concrete Sand": 0.737, "Ticino Sand": 0.55, "Longstone Sand": 0.15},
    "Cu":   {"Nevada Sand": 2.0,  "Toyoura Sand": 1.4,   "Concrete Sand": 5.3,   "Ticino Sand": 1.6,  "Longstone Sand": 1.42},
    "emax": {"Nevada Sand": 0.887, "Toyoura Sand": 2.655 / 1.364 - 1, "Concrete Sand": 0.790, "Ticino Sand": 0.934, "Longstone Sand": 0.995},
    "emin": {"Nevada Sand": 0.511, "Toyoura Sand": 2.655 / 1.664 - 1, "Concrete Sand": 0.456, "Ticino Sand": 0.582, "Longstone Sand": 0.614},
    "phi_cv_lit": {"Ticino Sand": 35.0, "Longstone Sand": 32.0},
})
# Typical literature values per sand (index properties vary between batches — a stated limitation).
# Longstone: Anastasopoulos et al. (2010), NTUA tests on the sand of the P2011SQF series, phi'_cv ≈ 32°.
# Ticino phi'_cv = 35°: Bellotti et al. (1998), as cited by Anastasopoulos et al. (2011).
P_CRUSH = 150.0                                   # kPa, Bolton's low-stress limit of the crushing term


def bolton_IR(Dr_pct, p_kpa):
    """Bolton (1986) relative dilatancy index with the low-stress rule of Bolton (1987), clipped to [0, 4]."""
    p = np.maximum(np.asarray(p_kpa, dtype=float), P_CRUSH)
    return np.clip(np.asarray(Dr_pct, dtype=float) / 100 * (10 - np.log(p)) - 1, 0, 4)


def add_soil_features(df):
    """Index properties, dry density, void ratio, porosity, Dr back-calculated from density (G7) and I_R."""
    out = df.join(SOIL, on="sand")
    out["rho_d"] = out["rho"] / (1 + out["w"] / 100)
    out["e"] = out["Gs"] * 1000 / out["rho_d"] - 1
    out["n_por"] = out["e"] / (1 + out["e"])
    out["Dr_check"] = 100 * (out["emax"] - out["e"]) / (out["emax"] - out["emin"])
    out["IR"] = bolton_IR(out["Dr"], out["q"])
    out["lAAc"] = np.log10(out["AAc"])
    out["lth"] = np.log10(out["th_cum"])
    return out


def g7_table(fc_ok):
    """Constraint G7: void ratio inside [e_min, e_max] and reported Dr consistent (±15 pp) with the density."""
    g7 = fc_ok.dropna(subset=["Dr_check"]).copy()
    g7["inside_limits"] = g7["Dr_check"].between(0, 100)
    g7["consistent"] = (g7["Dr"] - g7["Dr_check"]).abs() <= 15
    return (g7.groupby(["series", "sand"])
              .agg(Dr_reported=("Dr", "median"), Dr_from_density=("Dr_check", "median"), e=("e", "median"),
                   inside_limits=("inside_limits", "mean"), consistent=("consistent", "mean")).round(2))


def campaign_table(fc_ok):
    """One line per campaign: facility, test type, sand, size, load, density, how lengths and settlement were reported."""
    return (fc_ok.groupby("series")
              .agg(facility=("facility", "first"), test_type=("test_type", "first"), sand=("sand", "first"),
                   packets=("sL", "size"), events=("event", "nunique"), Dr=("Dr", "median"), q_kPa=("q", "median"),
                   A_over_Ac=("AAc", "median"), L_m=("L", "median"), sL_median=("sL", "median"),
                   lengths_reported_at=("reported_at", "first"), settlement_read_at=("settlement_at", "first"))
              .sort_values("packets", ascending=False))


# ----------------------------------------------------------------------------------------- moment–rotation records
def th_key(name):
    """Common key for a record file name (the mastersheet and the archive spell some names differently)."""
    s = Path(str(name)).stem.lower()
    s = re.sub(r"^(teisee|trisee)_", "", s)
    m = re.match(r"(case\d+)_m-theta", s)
    return m.group(1) if m else s


def read_th(path):
    """Read one moment–rotation record (txt, xlsx or csv; encodings and column names differ per lab) → columns m, th."""
    path = Path(path)
    if path.suffix == ".xlsx":
        df = pd.read_excel(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        enc = "utf-16" if path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff") else "latin1"
        df = pd.read_csv(path, sep="\t", encoding=enc)
    pick = lambda key: [c for c in df.columns if key in str(c).lower()][0]
    out = pd.DataFrame({"m": pd.to_numeric(df[pick("moment")], errors="coerce"),
                        "th": pd.to_numeric(df[pick("rotation")], errors="coerce")}).dropna()
    return out.reset_index(drop=True)


def record_index(fc, cache):
    """Records listed in the mastersheet (sand footings only) and the files found in the archive, matched by key."""
    files = {th_key(f.name): f for f in (Path(cache) / "forcy" / "th").iterdir()}
    meta = fc[~fc["on_clay"]].dropna(subset=["th_file"]).assign(key=lambda d: d["th_file"].map(th_key))
    return meta, files


def split_cycles(d, frac=0.3):
    """Cut a record into closed cycles: amplitude θ_a, secant stiffness K, loop energy A_w, damping ratio β = A_w/(4π·½Kθ_a²)."""
    th, m = d["th"].values, d["m"].values
    n = len(th)
    centre = pd.Series(th).rolling(max(5, n // 4), center=True, min_periods=1).median().values
    x = th - centre
    h = frac * (np.percentile(x, 99) - np.percentile(x, 1)) / 2
    state, starts = 0, []
    for i, v in enumerate(x):
        if state <= 0 and v > h:
            state = 1
            starts.append(i)
        elif state >= 0 and v < -h:
            state = -1
    cyc = []
    for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        tt, mm = th[a:b + 1], m[a:b + 1]
        tl, ml = np.r_[tt, tt[0]], np.r_[mm, mm[0]]
        Aw = np.sum(0.5 * (ml[1:] + ml[:-1]) * np.diff(tl))
        th_a = (tt.max() - tt.min()) / 2
        K = (mm.max() - mm.min()) / max(tt.max() - tt.min(), 1e-12)
        cyc.append(dict(cycle=k, theta_a=th_a, K=K, Aw=Aw,
                        beta=Aw / (4 * np.pi * 0.5 * K * th_a ** 2) if K > 0 and th_a > 0 else np.nan))
    return pd.DataFrame(cyc)


def loops_table(meta, files):
    """Cycles (θ_a, K, A_w, β) of every record found in the archive, with the test information."""
    rows = []
    for key, g in meta[meta["key"].isin(files)].groupby("key", sort=False):
        info = g.iloc[0]
        c = split_cycles(read_th(files[key]), 0.1 if info["facility"] == "PWRI Tsukuba" else 0.3)
        if c.empty:
            continue
        for k in ["series", "event", "packet", "sand", "Dr", "AAc", "AcA", "q", "rho", "facility", "test_type", "centrifuge"]:
            c[k] = info[k]
        c["file"] = files[key].name
        rows.append(c)
    return pd.concat(rows, ignore_index=True)


def loop_guards(loops):
    """Constraints on every cycle: G3 (no energy created), G4 (β ≤ 2/π, no loop beyond rigid-plastic), sensor noise, G1."""
    loops = loops.copy()
    loops["IR"] = bolton_IR(loops["Dr"], loops["q"])
    loops["m_lim"] = 1 - 1 / loops["AAc"]
    loops["Ap"] = 4 * loops["m_lim"] * loops["theta_a"]
    g = pd.DataFrame({"G3: Aw < 0 (energy created)": loops["Aw"] < 0,
                      "G4: beta > 2/pi": loops["beta"] > 2 / np.pi,
                      "G4: Aw > Ap (beyond rigid-plastic)": loops["Aw"] > loops["Ap"],
                      "noise: theta_a < 0.5 mrad": loops["theta_a"] < 5e-4,
                      "G1: A/Ac < 1": loops["AAc"] < 1})
    loops["valid"] = ~g.any(axis=1)
    return loops, g
