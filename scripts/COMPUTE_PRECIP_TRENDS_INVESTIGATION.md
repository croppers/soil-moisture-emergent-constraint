# Investigation Report: compute_precipitation_trends.py

## Summary
Enhanced `compute_precipitation_trends.py` with comprehensive debug outputs, error handling improvements, and support for both flat and subdirectory data structures.

## Issues Found and Fixed

### 1. **Shebang Typo**
- **Issue**: Line 1 had `w#!/usr/bin/env python3` instead of `#!/usr/bin/env python3`
- **Fixed**: Corrected the shebang line

### 2. **Data Directory Structure Mismatch**
- **Issue**: Script expected `data/cmip6_pr_ssp370/` with model subdirectories, but data is actually in `data/model_data/pr/` as a flat structure
- **Fixed**: Added logic to:
  - Detect data structure (flat vs subdirectory)
  - Automatically find alternative data locations
  - Handle both structures appropriately

### 3. **Limited Debug Information**
- **Issue**: Original script had minimal debugging output
- **Fixed**: Added comprehensive debug outputs including:
  - Path resolution information
  - File discovery and grouping
  - Data shape and dimension information
  - Coordinate transformations
  - Time range verification
  - Calculation steps (means, conversions, etc.)

### 4. **Error Handling**
- **Issue**: Limited error messages and no traceback information
- **Fixed**: Added:
  - Full traceback printing in debug mode
  - Better error messages with context
  - Alternative path checking

## Key Enhancements

### Debug Mode
- Added `DEBUG = True` flag (can be set to `False` to reduce output)
- All debug messages prefixed with `[DEBUG]` for easy filtering

### Path Resolution
- Script now resolves absolute paths for better debugging
- Checks multiple alternative data locations
- Provides clear feedback about which path is being used

### Data Structure Handling
- **Subdirectory structure**: Original behavior (one directory per model)
- **Flat structure**: New behavior (all files in one directory, grouped by model name from filename)

### Calculation Verification
- Debug outputs show:
  - Input data shapes and dimensions
  - Coordinate ranges (lat/lon)
  - Time ranges
  - Unit conversions (kg/m²/s to mm/day)
  - Period means and percentage changes

## How Precipitation Change is Calculated

### For Panel (a) x-axis:
1. **Data Loading**: Loads CMIP6 precipitation data from NetCDF files
2. **Regional Selection**: Selects region 32-45°N, 245-260°E (≈ -115° to -100°W)
3. **Spatial Averaging**: Cosine-latitude weighted mean over the region
4. **Temporal Averaging**: 
   - Resample to annual means
   - Calculate mean for historical period (2015-2044)
   - Calculate mean for future period (2070-2099)
5. **Unit Conversion**: Convert from kg/m²/s to mm/day (multiply by 86400)
6. **Change Calculation**: `PR_Change_mm_day = fut_precip_mmday - hist_precip_mmday`

**Note**: This is an **absolute change** in mm/day, not a percentage change.

## Testing

### Path Test Script
Created `test_precip_paths.py` to verify path resolution without requiring xarray.

### Current Status
- Script enhanced with debug outputs ✓
- Handles both data structures ✓
- Better error handling ✓
- Ready for testing with actual data (requires xarray and dependencies)

## Recommendations

1. **Run the script** with debug mode enabled to verify calculations
2. **Compare results** with existing `data/cmip6_precipitation_trends.csv` to ensure consistency
3. **Consider setting `DEBUG = False`** for production runs to reduce output
4. **Verify time periods** match expectations (2015-2044 vs 1980-2014 used elsewhere)

## Files Modified
- `scripts/compute_precipitation_trends.py` - Enhanced with debug outputs and flat structure support
- `scripts/test_precip_paths.py` - New test script for path verification






