# Soil Moisture Climate Change Analysis

Self-contained code repository for generating climate change analysis figures examining soil moisture responses to climate forcing in the Western United States.

## Overview

This repository contains all scripts needed to generate main figures (1-5) and supplemental figures (S1-S4) for soil moisture climate change analysis. The analysis compares CMIP6 climate models with WUS-D3 regional downscaling and observational datasets.

## Repository Structure

```
.
├── generate_all_figures.py           # Master script to generate all figures
├── scripts/
│   ├── generate_figure_1.py          # Main figures
│   ├── generate_figure_2.py
│   ├── generate_figure_3.py
│   ├── generate_figure_4.py
│   ├── generate_figure_5.py
│   ├── generate_figure_s1.py         # Supplemental figures
│   ├── generate_figure_s2.py
│   ├── generate_figure_s3.py
│   ├── generate_figure_s4.py
│   ├── compute_metrics_utils.py      # Shared utilities
│   └── [analysis scripts...]
├── output/
│   ├── figures/                      # Generated main figures
│   └── figures_supplemental/         # Generated supplemental figures
├── data/                             # [NOT INCLUDED - See Data Requirements]
├── SCRIPT_INVENTORY.md               # Complete script documentation
├── SELF_CONTAINED_VERIFICATION.md    # Self-containment verification
└── README.md                         # This file
```

## Generated Figures

### Main Figures
- **Figure 1:** Soil moisture percentage change spatial patterns
- **Figure 2:** Seasonal soil moisture climatology comparison
- **Figure 3:** Historical amplitude vs. percentage change
- **Figure 4:** Soil depth effects on moisture response
- **Figure 5:** Precipitation and P-E vs. soil moisture changes

### Supplemental Figures
- **Figure S1:** Additional spatial analysis
- **Figure S2:** Synthetic soil bucket model analysis
- **Figure S3:** Snow water equivalent vs. soil moisture comparison
- **Figure S4:** Seasonal amplitude analysis

## Requirements

### Software Dependencies
```bash
# Python 3.8+
numpy
pandas
xarray
matplotlib
cartopy
netCDF4
scipy
tqdm
```

### Installation
```bash
pip install numpy pandas xarray matplotlib cartopy netCDF4 scipy tqdm
```

Or with conda:
```bash
conda install -c conda-forge numpy pandas xarray matplotlib cartopy netCDF4 scipy tqdm
```

## Data Requirements

⚠️ **This repository contains code only. Data files (~36GB) must be obtained separately.**

### Required Data Structure
The following data directories are required in the `data/` folder:

```
data/
├── cmip6_evap/              # CMIP6 evaporation data (~10GB)
├── cmip6_snw/               # CMIP6 snow data (~6.4GB)
├── cmip6_tas/               # CMIP6 temperature data (~10GB)
├── era5_wrf_data/           # ERA5-WRF regional data (~326MB)
├── model_data/              # WUS-D3 model outputs (~4.1GB)
├── obs_data/                # Observational datasets (~2.2MB)
├── percentage_change_data/  # Percentage change metrics (~18MB)
├── regional_global_correlation_data/  # Correlation data (~3MB)
├── seasonal_amplitude_data/ # Seasonal amplitude metrics (~24MB)
├── snow/                    # Snow climatology data (~3.1GB)
└── timeseries_data/         # Regional time series (~varies)
```

### Data Sources

**CMIP6 Data:**
- Available from: [ESGF CMIP6 Archive](https://esgf-node.llnl.gov/projects/cmip6/)
- Variables needed: `tas`, `evspsbl`, `snw`, `pr`, `mrro`
- Scenarios: historical (1850-2014), SSP3-7.0 (2015-2100)
- Models: 21 models (see paper for complete list)

**ERA5 Data:**
- Available from: [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- Variables: soil moisture, snow water equivalent
- Period: 1980-2014

**WUS-D3 Regional Model:**
- Contact authors for WUS-D3 downscaled data
- Resolution: 9km and 45km

**Observational Data:**
- SMAP, SMOS, GLDAS, ERA5-Land, SoMo.ml, CASM
- Various sources (see paper references)

### Setting Up Data

1. Create the `data/` directory structure as shown above
2. Download or obtain required datasets
3. Organize files according to the expected structure
4. Run `generate_all_figures.py` to verify setup

## Usage

### Generate All Figures
```bash
python generate_all_figures.py
```

This will generate all figures sequentially and save them to `output/figures/` and `output/figures_supplemental/`.

### Generate Individual Figures
```bash
python scripts/generate_figure_1.py
python scripts/generate_figure_2.py
# ... etc
```

### Expected Runtime
- **Figure 1:** ~30 seconds
- **Figure 2:** ~1 minute
- **Figure 3:** ~2 minutes
- **Figure 4:** ~30 seconds
- **Figure 5:** ~3 minutes
- **Figure S1:** ~5 minutes (correlation analysis)
- **Figure S2:** ~5 seconds (synthetic model)
- **Figure S3:** ~30 seconds
- **Figure S4:** ~1 minute

**Total:** ~15-20 minutes for all figures

## Features

✅ **Self-contained:** All scripts use relative paths  
✅ **First-principles:** Metrics computed from raw data  
✅ **Reproducible:** Deterministic outputs  
✅ **Documented:** Complete script inventory included  
✅ **Modular:** Individual figure scripts can run independently  

## Output

Generated figures are saved as high-resolution PNG files:
- **Main figures:** `output/figures/figure_1.png` through `figure_5.png`
- **Supplemental:** `output/figures_supplemental/figure_s1.png` through `figure_s4.png`
- **Resolution:** 300 DPI
- **Format:** PNG with tight bounding box

## Documentation

- **SCRIPT_INVENTORY.md** - Complete inventory of all Python scripts
- **SELF_CONTAINED_VERIFICATION.md** - Verification of self-containment

## Storage Requirements

- **Code repository:** ~10-20 MB
- **Data files (not included):** ~36 GB
- **Output figures:** ~5-10 MB
- **Total (with data):** ~36 GB

## Citation

[Add your paper citation here when published]

## License

[Add your license here - e.g., MIT, GPL, CC-BY-4.0, etc.]

## Contact

For questions about the code or data access:
- [Your name and email]
- [Lab/Institution website]

## Acknowledgments

This work uses data from:
- CMIP6 climate models
- ERA5 reanalysis (Copernicus Climate Change Service)
- SMAP, SMOS, and other observational products
- WUS-D3 regional downscaling project
