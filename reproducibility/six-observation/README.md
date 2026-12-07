# Six-product soil-moisture reproduction

This directory reproduces the source-data rerun for the revised soil-moisture manuscript. It is self-contained from the included **post-processed regional series**; no Earthdata login, global archives, or downloads are needed to run it. It does not replace the repository's historical scripts. It reproduces Figures 2, 3, 4, S3, S4, S7, and S8 and global CMIP6 Table S5. It does **not** claim to reproduce Figure 5 or the original submission byte-for-byte.

## Run

From this directory, with Python 3.11 or newer:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rebuild.py
python verify.py
```

Outputs are written to `generated/`; the verifier checks five numerical outputs against `expected/` and verifies exact within-run agreement of the 24-model global R and p in Table S5 with Figures 3 and S3. Gzip files are ordinary CSV or JSON and are read directly. Reference results: observed amplitude **6.09 ± 3.33 kg/m²**; absolute-predictor conditioned change **−4.00 ± 3.54%** (global CMIP6) and **−4.57 ± 2.58%** (WUS-D3). Excluding three models in global CMIP6, spread reduction is **9.24%** with absolute amplitude and **2.13%** with normalized amplitude.

## Data and methods

All products were reduced over 32–45°N and 100–115°W. The input files are regional research summaries, not a redistribution of the source grids. Underlying dataset terms and required attribution remain with each source. The source notes and numerical methods describe this reconstruction, not unspecified choices from the first submission.

- `inputs/observations/` contains six product series. Calendar-month climatologies use the full available period for each product; max minus min gives each product's amplitude and amplitude divided by its own climatological mean gives its normalized amplitude. The reported observation band is the mean and population standard deviation of the six amplitudes.
- [SoMo.ml layer 1](https://figshare.com/articles/dataset/SoMo_ml_Layer_1/13052792) ([dataset paper](https://doi.org/10.1038/s41597-021-00964-1)): 2000–2019, cosine-weighted regional monthly series.
- [CASM](https://doi.org/10.5281/zenodo.7072512) ([dataset paper](https://doi.org/10.1038/s41597-023-02053-x)): June 2002–August 2020; equal weighting on the native equal-area grid.
- [ERA5](https://doi.org/10.24381/cds.adbb2d47), via the [AWS Earthmover archive](https://registry.opendata.aws/earthmover-era5/): 1940–2024. [ERA5-Land](https://doi.org/10.24381/cds.e2161bac), via the [Open-Meteo AWS archive](https://registry.opendata.aws/open-meteo/): 1950–2024. Both are cosine-weighted regional reductions. Contains modified Copernicus Climate Change Service information (1940–2024). The European Commission and ECMWF are not responsible for any use that may be made of the Copernicus information or data it contains.
- [NASA GES DISC GLDAS Noah 0.25°, monthly v2.1](https://doi.org/10.5067/SXAVCZFAQLNO), January 2000–December 2024, all 300 months. Cosine-weighted native 0–10 cm `SoilMoi0_10cm_inst`, excluding missing cells. Per-month source filenames and SHA-256 of the source subsets are in the regional CSV. The input file stores both native/unweighted and cosine-weighted means; only the latter enters the constraint.
- [NASA NSIDC SMAP Enhanced L3 V6](https://doi.org/10.5067/M20OXIZHY3RJ), 2015-03-31–2023-12-31, all 3,115 days listed for that interval, with 83 calendar days absent from the archive. [Retrieval flag guide](https://nsidc.org/data/documentation/smap-enhanced-l3-radiometer-global-and-polar-grid-daily-9-km-ease-grid-soil-moisture-version-6-user). Use good retrievals (flags 0 or 8); average AM and PM at each available cell, then available native equal-area cells, days within a month, and years within each calendar month. The 0–10 cm equivalent is calculated as volumetric fraction × 100 kg/m², assuming moisture is uniform with depth, even though the satellite senses approximately the top 5 cm. The gzipped daily CSV includes coverage counts and alternate QA/overpass reductions. The source manifest lists archive granule names and source-subset checksums. A date with no usable retrievals is missing, not zero. Source subsets are not included.
- `inputs/cmip6_regional_monthly.csv.gz` contains the 24 global CMIP6 `mrsos` (Lmon) series (1980–2014 and 2070–2100, SSP3-7.0). The main workflow interpolates to 1° regional grid-cell centers and weights by cosine latitude. `inputs/cmip6_sources.csv` records model, member, historical and future source identifiers and archive. See [CMIP data citations and licenses](https://www.wcrp-cmip.org/cmip-data-citation-and-licenses/) and the model-specific sources in that CSV. Apply each source's terms; the repository does not relicense model data.
- `inputs/wusd3_monthly.csv.gz` contains the 14 [WUS-D3](https://registry.opendata.aws/wrf-cmip6/) regular d01 (45 km) model-member runs, cosine-weighted over regional cells. Historical data cover September 1980–December 2014; future data use complete calendar years 2070–2099. `days` records the source coverage for each monthly reduction. For Figure S4 `inputs/matched_parents_monthly.csv.gz` supplies the three alternate global driving members; the filenames retained in its `source` column include exact ensemble member, grid and archive version.
- Table S5 contains only the 24 global CMIP6 models and the 21-model subset excluding CanESM5, CanESM5-1, and KACE-1-0-G. Pearson p-values are nominal two-sided values. Gaussian conditioning uses the observational mean and spread with the consistent model data; changing observations can alter conditioned estimates and spread reduction, not model-only R and p.
