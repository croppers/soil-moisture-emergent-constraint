# Missing Evaporation Data Download Guide

## Summary

All 3 missing models **HAVE evaporation data available on ESGF**:

1. **CanESM5-1** - ✓ Available (100 historical datasets, 21 ssp370 datasets)
2. **KACE-1-0-G** - ✓ Available (12 historical datasets, 10 ssp370 datasets)  
3. **UKESM1-0-LL** - ✓ Available (48 historical datasets, 21 ssp370 datasets)

## Download Methods

### Method 1: ESGF Web Interface (Recommended)

1. Go to: https://esgf-node.llnl.gov/search/cmip6/

2. For each model, search with these parameters:
   - **variable_id**: `evspsbl`
   - **source_id**: `CanESM5-1` (or `KACE-1-0-G` or `UKESM1-0-LL`)
   - **experiment_id**: `historical` or `ssp370`
   - **table_id**: `Amon`
   - **frequency**: `mon`

3. Select the datasets you want (typically use `r1i1p1f1` or `r1i1p1f2` variant)

4. Click "Download" and select "HTTPServer" or "Wget Script"

5. Download the files to: `data/cmip6_evap/<model_name>/`

### Method 2: ESGF Wget Script Generator

1. Go to: https://esgf-node.llnl.gov/esg-search/wget

2. Fill in the search form:
   - Project: CMIP6
   - Experiment: historical or ssp370
   - Variable: evspsbl
   - Source: CanESM5-1 (or KACE-1-0-G or UKESM1-0-LL)
   - Table: Amon
   - Frequency: mon

3. Click "Generate Script"

4. Save the generated wget script

5. Run: `bash <wget_script>`

**Note**: You may need ESGF credentials. Register at: https://esgf-node.llnl.gov/

### Method 3: Direct Search URLs

You can use these direct search URLs:

**CanESM5-1 Historical:**
https://esgf-node.llnl.gov/search/cmip6/?project=CMIP6&experiment_id=historical&variable_id=evspsbl&source_id=CanESM5-1&table_id=Amon&frequency=mon

**CanESM5-1 SSP370:**
https://esgf-node.llnl.gov/search/cmip6/?project=CMIP6&experiment_id=ssp370&variable_id=evspsbl&source_id=CanESM5-1&table_id=Amon&frequency=mon

**KACE-1-0-G Historical:**
https://esgf-node.llnl.gov/search/cmip6/?project=CMIP6&experiment_id=historical&variable_id=evspsbl&source_id=KACE-1-0-G&table_id=Amon&frequency=mon

**KACE-1-0-G SSP370:**
https://esgf-node.llnl.gov/search/cmip6/?project=CMIP6&experiment_id=ssp370&variable_id=evspsbl&source_id=KACE-1-0-G&table_id=Amon&frequency=mon

**UKESM1-0-LL Historical:**
https://esgf-node.llnl.gov/search/cmip6/?project=CMIP6&experiment_id=historical&variable_id=evspsbl&source_id=UKESM1-0-LL&table_id=Amon&frequency=mon

**UKESM1-0-LL SSP370:**
https://esgf-node.llnl.gov/search/cmip6/?project=CMIP6&experiment_id=ssp370&variable_id=evspsbl&source_id=UKESM1-0-LL&table_id=Amon&frequency=mon

## File Naming Convention

After downloading, files should be named like:
- `evspsbl_Amon_<model>_historical_*.nc`
- `evspsbl_Amon_<model>_ssp370_*.nc`

Place them in: `data/cmip6_evap/<model_name>/`

## Variant Selection

For consistency with existing data, use these variants:
- **CanESM5-1**: `r1i1p1f1` (or `r1i1p2f1`)
- **KACE-1-0-G**: `r1i1p1f1`
- **UKESM1-0-LL**: `r1i1p1f2`

## Verification

After downloading, verify the files work by running:
```bash
python scripts/check_missing_evap_data.py
```

This should show all 3 models now have evaporation data available.

## Alternative: Pangeo Cloud (if ESGF is unavailable)

If ESGF is down or slow, you can try using Pangeo's CMIP6 catalog:
- Requires `intake-esm` package
- Catalog URL: https://storage.googleapis.com/cmip6/pangeo-cmip6.json
- See `scripts/download_cmip6_evap_pangeo.py` for reference

However, Pangeo may not have all variants available.

## Notes

- ESGF servers can be slow or temporarily unavailable (503 errors are common)
- Some ESGF nodes require registration and authentication
- Downloads can be large (several GB per model/experiment)
- Make sure you have enough disk space








