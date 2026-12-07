"""Regional observational cycles on the manuscript's 0–10 cm mass basis."""
import json
import gzip
import pandas as pd

def observation_cycles(root, policy="good_pooled_mm"):
    root = root.resolve()
    o = root/"inputs/observations"
    n = o
    smap_meta = json.loads(gzip.decompress((n/"smap_manifest.json.gz").read_bytes()))
    if not smap_meta["complete"] or smap_meta["validated"] != 3115:
        raise RuntimeError(f"SMAP incomplete: {smap_meta['validated']}/3115 verified days")
    sm = pd.read_csv(n/"smap_daily.csv.gz", parse_dates=["date"])
    expected = set(smap_meta["files"])
    if not (len(sm) == len(expected) == 3115 and sm.date.is_unique
            and set(sm.date.dt.strftime("%Y-%m-%d")) == expected):
        raise RuntimeError("Daily SMAP rows disagree with the validated archive inventory")
    gl = pd.read_csv(n/"gldas_monthly.csv")
    if set(gl.month) != set(pd.period_range("2000-01", "2024-12", freq="M").astype(str)) or not gl.month.is_unique:
        raise RuntimeError("GLDAS must contain 300 distinct months")
    products = [
        ("SoMo.ml", pd.read_csv(o/"somo_monthly_2000_2019.csv"), "cos"),
        ("CASM", pd.read_csv(o/"casm_monthly.csv"), "native"),
        ("ERA5", pd.read_csv(o/"ERA5_aws_monthly.csv"), "cos"),
        ("ERA5-Land", pd.read_csv(o/"ERA5_Land_aws_monthly.csv"), "cos"),
        ("GLDAS", gl.assign(month=gl.month.str[-2:].astype(int)), "mean_coslat_kg_m2"),
    ]
    oc = pd.DataFrame({k: x.groupby("month")[v].mean() for k,x,v in products})
    policycols = [c for c in sm if c.endswith("_mm")]
    monthly = sm.groupby(sm.date.dt.to_period("M"))[policycols].mean()
    alt = monthly.groupby(monthly.index.month).mean()
    oc["SMAP V6"] = alt[policy]
    if oc.shape != (12,6) or oc.isna().any().any():
        raise RuntimeError("Not all six products have valid values in all calendar months")
    return oc, monthly, alt

def summaries(cycle):
    amplitude = cycle.max() - cycle.min()
    return pd.DataFrame({"absolute": amplitude, "normalized": amplitude / cycle.mean(),
                         "climatological_mean":cycle.mean()})
