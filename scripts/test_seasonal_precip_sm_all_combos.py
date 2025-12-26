#!/usr/bin/env python3
"""
Test figure: All combinations of seasonal precipitation change vs seasonal SM change in CMIP6
Tests all possible season-to-season correlations.
"""

import os
import sys
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
CMIP6_DATA_DIR = 'data/model_data/pr'
OUTPUT_DIR = 'output/figures'

# Regional bounds (same as other analyses)
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)  # -180 to 180 convention
REGION_LON_BOUNDS_360 = (245, 260)    # 0-360 convention

# Time periods (matching other analyses)
HIST_PERIOD = ('1980-01-01', '2014-12-31')
FUT_PERIOD = ('2070-01-01', '2099-12-31')

# Season definitions (month numbers)
SEASONS = {
    'DJF': [12, 1, 2],   # Dec, Jan, Feb
    'MAM': [3, 4, 5],    # Mar, Apr, May
    'JJA': [6, 7, 8],    # Jun, Jul, Aug
    'SON': [9, 10, 11]   # Sep, Oct, Nov
}

def get_regional_mean_series(data_array, lat_bounds, lon_bounds_180):
    """Calculate regional mean time series from a DataArray."""
    processed_da = data_array.copy()
    
    # Find coordinate names
    lat_coord_names = ['lat', 'latitude', 'nav_lat', 'LATITUDE', 'LAT', 'lat2d']
    lon_coord_names = ['lon', 'longitude', 'nav_lon', 'LONGITUDE', 'LON', 'lon2d']
    
    actual_lat_coord, actual_lon_coord = None, None
    for lc_name in lat_coord_names:
        if lc_name in processed_da.coords or lc_name in processed_da.dims:
            actual_lat_coord = lc_name
            break
    for lc_name in lon_coord_names:
        if lc_name in processed_da.coords or lc_name in processed_da.dims:
            actual_lon_coord = lc_name
            break
    
    if not actual_lat_coord or not actual_lon_coord:
        return None
    
    # Handle 2D coordinates
    if processed_da[actual_lat_coord].ndim == 2 and processed_da[actual_lon_coord].ndim == 2:
        lat_vals = processed_da[actual_lat_coord].values
        lon_vals = processed_da[actual_lon_coord].values
        
        # Convert longitude to -180 to 180 if needed
        if np.any(lon_vals > 180):
            lon_vals = ((lon_vals + 180) % 360) - 180
        
        mask = (
            (lat_vals >= lat_bounds[0]) &
            (lat_vals <= lat_bounds[1]) &
            (lon_vals >= lon_bounds_180[0]) &
            (lon_vals <= lon_bounds_180[1])
        )
        
        masked_data = processed_da.where(mask)
        return masked_data.mean(dim=[actual_lat_coord, actual_lon_coord], skipna=True)
    
    # Handle 1D coordinates
    if np.any(processed_da[actual_lon_coord] > 180):
        processed_da = processed_da.assign_coords(
            {actual_lon_coord: (((processed_da[actual_lon_coord] + 180) % 360) - 180)}
        )
    
    mask = (
        (processed_da[actual_lat_coord] >= lat_bounds[0]) &
        (processed_da[actual_lat_coord] <= lat_bounds[1]) &
        (processed_da[actual_lon_coord] >= lon_bounds_180[0]) &
        (processed_da[actual_lon_coord] <= lon_bounds_180[1])
    )
    
    selected_region = processed_da.where(mask, drop=False)
    if not selected_region.notnull().any():
        return None
    
    spatial_dims_to_reduce = []
    if processed_da[actual_lat_coord].ndim == 1 and actual_lat_coord in processed_da.dims:
        spatial_dims_to_reduce.append(actual_lat_coord)
    if processed_da[actual_lon_coord].ndim == 1 and actual_lon_coord in processed_da.dims:
        spatial_dims_to_reduce.append(actual_lon_coord)
    
    if len(spatial_dims_to_reduce) < 2:
        non_time_dims = [d for d in processed_da.dims if 'time' not in d.lower() and d not in ['month', 'bnds', 'lev']]
        if len(non_time_dims) >= 2:
            spatial_dims_to_reduce = non_time_dims[:2]
        else:
            return None
    
    try:
        regional_series = selected_region.mean(dim=spatial_dims_to_reduce, skipna=True)
        return regional_series
    except Exception:
        return None

def process_model_precipitation(model_name):
    """Process precipitation data for a single model and calculate seasonal and annual changes."""
    model_path = Path(CMIP6_DATA_DIR)
    
    # Find files for this model - look in both main directory and subdirectories
    hist_files = sorted(list(model_path.glob(f'pr_Amon_{model_name}_historical*.nc')) + 
                       list(model_path.glob(f'{model_name}/pr_Amon_{model_name}_historical*.nc')))
    fut_files = sorted(list(model_path.glob(f'pr_Amon_{model_name}_ssp370*.nc')) + 
                      list(model_path.glob(f'{model_name}/pr_Amon_{model_name}_ssp370*.nc')))
    
    if not hist_files or not fut_files:
        return None
    
    try:
        # Load and concatenate historical files
        hist_datasets = []
        for f in hist_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars:
                    hist_datasets.append(ds['pr'])
                ds.close()
            except:
                continue
        
        if not hist_datasets:
            return None
        
        hist_data = xr.concat(hist_datasets, dim='time').sortby('time')
        # Use year-based selection to handle different calendars
        hist_data = hist_data.sel(time=(hist_data['time.year'] >= 1980) & 
                                  (hist_data['time.year'] <= 2014))
        
        # Load and concatenate future files
        fut_datasets = []
        for f in fut_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars:
                    fut_datasets.append(ds['pr'])
                ds.close()
            except:
                continue
        
        if not fut_datasets:
            return None
        
        fut_data = xr.concat(fut_datasets, dim='time').sortby('time')
        # Use year-based selection to handle different calendars
        fut_data = fut_data.sel(time=(fut_data['time.year'] >= 2070) & 
                               (fut_data['time.year'] <= 2099))
        
        # Calculate regional means
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None:
            return None
        
        # Calculate seasonal means and changes
        seasonal_changes = {}
        
        for season_name, season_months in SEASONS.items():
            # Historical seasonal mean
            hist_seasonal = hist_regional.sel(time=hist_regional['time.month'].isin(season_months))
            if hist_seasonal.time.size == 0:
                continue
            hist_mean = float(hist_seasonal.mean(dim='time', skipna=True).item())
            
            # Future seasonal mean
            fut_seasonal = fut_regional.sel(time=fut_regional['time.month'].isin(season_months))
            if fut_seasonal.time.size == 0:
                continue
            fut_mean = float(fut_seasonal.mean(dim='time', skipna=True).item())
            
            # Calculate change (mm/day)
            change = fut_mean - hist_mean
            seasonal_changes[season_name] = change
        
        # Calculate annual mean change
        hist_annual_mean = float(hist_regional.mean(dim='time', skipna=True).item())
        fut_annual_mean = float(fut_regional.mean(dim='time', skipna=True).item())
        annual_change = fut_annual_mean - hist_annual_mean
        seasonal_changes['Annual'] = annual_change
        
        return seasonal_changes
        
    except Exception as e:
        print(f"  Error processing {model_name}: {e}")
        return None

def get_seasonal_sm_change_data():
    """Get seasonal soil moisture change data from timeseries files."""
    sm_data = {}
    
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    hist_models = set(str(m).upper() for m in ds_hist.model.values)
                    fut_models = set(str(m).upper() for m in ds_fut.model.values)
                    common_models = hist_models & fut_models
                    
                    for model_name in common_models:
                        try:
                            hist_model_name = [m for m in ds_hist.model.values if str(m).upper() == model_name][0]
                            fut_model_name = [m for m in ds_fut.model.values if str(m).upper() == model_name][0]
                            
                            hist_ts = ds_hist['regional_mean_sm'].sel(model=hist_model_name)
                            fut_ts = ds_fut['regional_mean_sm'].sel(model=fut_model_name)
                            
                            hist_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & 
                                                   (hist_ts['time.year'] <= 2014))
                            fut_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & 
                                                 (fut_ts['time.year'] <= 2099))
                            
                            if hist_data.time.size > 0 and fut_data.time.size > 0:
                                seasonal_changes = {}
                                
                                # Calculate seasonal changes
                                for season_name, season_months in SEASONS.items():
                                    # Historical seasonal mean
                                    hist_seasonal = hist_data.sel(time=hist_data['time.month'].isin(season_months))
                                    if hist_seasonal.time.size > 0:
                                        hist_mean = float(hist_seasonal.mean(dim='time', skipna=True).item())
                                        
                                        # Future seasonal mean
                                        fut_seasonal = fut_data.sel(time=fut_data['time.month'].isin(season_months))
                                        if fut_seasonal.time.size > 0:
                                            fut_mean = float(fut_seasonal.mean(dim='time', skipna=True).item())
                                            
                                            if not np.isnan(hist_mean) and not np.isnan(fut_mean) and hist_mean != 0:
                                                pct_change = ((fut_mean - hist_mean) / hist_mean) * 100.0
                                                if not np.isnan(pct_change):
                                                    seasonal_changes[season_name] = pct_change
                                
                                # Calculate annual SM change
                                hist_annual_mean = float(hist_data.mean(dim='time', skipna=True).item())
                                fut_annual_mean = float(fut_data.mean(dim='time', skipna=True).item())
                                if not np.isnan(hist_annual_mean) and not np.isnan(fut_annual_mean) and hist_annual_mean != 0:
                                    annual_pct_change = ((fut_annual_mean - hist_annual_mean) / hist_annual_mean) * 100.0
                                    if not np.isnan(annual_pct_change):
                                        seasonal_changes['Annual'] = annual_pct_change
                                
                                if seasonal_changes:
                                    sm_data[model_name] = seasonal_changes
                        except Exception as e:
                            continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
        import traceback
        traceback.print_exc()
    
    return sm_data

def main():
    print("=== All Combinations: Seasonal Precip Change vs Seasonal SM Change ===\n")
    
    # Get seasonal SM change data
    print("Loading seasonal soil moisture change data...")
    sm_data = get_seasonal_sm_change_data()
    print(f"  Found SM data for {len(sm_data)} models\n")
    
    # Get list of models from precipitation files (check both main dir and subdirs)
    pr_files = (list(Path(CMIP6_DATA_DIR).glob('pr_Amon_*_historical*.nc')) + 
                list(Path(CMIP6_DATA_DIR).glob('*/pr_Amon_*_historical*.nc')))
    model_names = set()
    for f in pr_files:
        parts = f.name.split('_')
        if len(parts) >= 3:
            model_name = parts[2]
            model_names.add(model_name)
    
    model_names = sorted(model_names)
    print(f"Processing precipitation data for {len(model_names)} models...\n")
    
    # Process each model
    all_data = []
    
    for model_name in model_names:
        # Check if we have SM data for this model
        model_key = model_name.upper()
        if model_key not in sm_data:
            continue
        
        sm_seasonal_changes = sm_data[model_key]
        precip_seasonal_changes = process_model_precipitation(model_name)
        
        if precip_seasonal_changes and sm_seasonal_changes:
            row = {'model': model_name}
            # Add precipitation changes with prefix
            for season, change in precip_seasonal_changes.items():
                row[f'PR_{season}'] = change
            # Add SM changes with prefix
            for season, change in sm_seasonal_changes.items():
                row[f'SM_{season}'] = change
            all_data.append(row)
            print(f"  ✓ {model_name}: {len(precip_seasonal_changes)} precip seasons, {len(sm_seasonal_changes)} SM seasons")
    
    if not all_data:
        print("No data available for analysis")
        return
    
    df = pd.DataFrame(all_data)
    print(f"\nSuccessfully processed {len(df)} models\n")
    
    # Calculate correlations for all combinations
    print("=== Correlation Matrix: Precip Season (rows) vs SM Season (cols) ===\n")
    
    # Create correlation matrix (include Annual)
    precip_seasons = sorted(SEASONS.keys()) + ['Annual']
    sm_seasons = sorted(SEASONS.keys()) + ['Annual']
    
    correlation_matrix = np.full((len(precip_seasons), len(sm_seasons)), np.nan)
    pvalue_matrix = np.full((len(precip_seasons), len(sm_seasons)), np.nan)
    n_matrix = np.full((len(precip_seasons), len(sm_seasons)), 0)
    
    for i, pr_season in enumerate(precip_seasons):
        for j, sm_season in enumerate(sm_seasons):
            pr_col = f'PR_{pr_season}'
            sm_col = f'SM_{sm_season}'
            
            if pr_col in df.columns and sm_col in df.columns:
                combo_data = df[[pr_col, sm_col]].dropna()
                if len(combo_data) >= 2:
                    x_vals = combo_data[pr_col].values
                    y_vals = combo_data[sm_col].values
                    slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
                    correlation_matrix[i, j] = r_val
                    pvalue_matrix[i, j] = p_val
                    n_matrix[i, j] = len(combo_data)
    
    # Print correlation matrix
    print("Correlation coefficients (R):")
    print("        ", end="")
    for sm_season in sm_seasons:
        print(f"{sm_season:>8}", end="")
    print()
    for i, pr_season in enumerate(precip_seasons):
        print(f"{pr_season:8}", end="")
        for j in range(len(sm_seasons)):
            if not np.isnan(correlation_matrix[i, j]):
                print(f"{correlation_matrix[i, j]:8.3f}", end="")
            else:
                print(f"{'---':>8}", end="")
        print()
    
    print("\nP-values:")
    print("        ", end="")
    for sm_season in sm_seasons:
        print(f"{sm_season:>8}", end="")
    print()
    for i, pr_season in enumerate(precip_seasons):
        print(f"{pr_season:8}", end="")
        for j in range(len(sm_seasons)):
            if not np.isnan(pvalue_matrix[i, j]):
                print(f"{pvalue_matrix[i, j]:8.3f}", end="")
            else:
                print(f"{'---':>8}", end="")
        print()
    
    # Create figure with heatmap
    print("\nCreating figure...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Heatmap of correlation coefficients
    im1 = ax1.imshow(correlation_matrix, cmap='RdBu_r', vmin=-0.8, vmax=0.8, aspect='auto')
    
    # Add text annotations
    for i in range(len(precip_seasons)):
        for j in range(len(sm_seasons)):
            if not np.isnan(correlation_matrix[i, j]):
                r_val = correlation_matrix[i, j]
                p_val = pvalue_matrix[i, j]
                n_val = n_matrix[i, j]
                
                # Determine significance marker
                if p_val < 0.001:
                    sig = "***"
                elif p_val < 0.01:
                    sig = "**"
                elif p_val < 0.05:
                    sig = "*"
                else:
                    sig = ""
                
                # Text color based on correlation value
                text_color = 'white' if abs(r_val) > 0.4 else 'black'
                
                ax1.text(j, i, f'{r_val:.2f}\n{sig}\n(n={n_val})',
                        ha='center', va='center', fontsize=9, fontweight='bold',
                        color=text_color)
    
    ax1.set_xticks(range(len(sm_seasons)))
    ax1.set_xticklabels(sm_seasons)
    ax1.set_yticks(range(len(precip_seasons)))
    ax1.set_yticklabels(precip_seasons)
    ax1.set_xlabel('SM Change Season', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Precipitation Change Season', fontsize=12, fontweight='bold')
    ax1.set_title('Correlation Coefficients (R)', fontsize=13, fontweight='bold')
    
    # Add colorbar
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Correlation (R)', fontsize=11)
    
    # Heatmap of p-values (log scale for better visualization)
    pvalue_display = pvalue_matrix.copy()
    pvalue_display[pvalue_display > 0.05] = 1.0  # Non-significant
    pvalue_display[pvalue_display < 0.001] = 0.001  # Very significant
    pvalue_display[np.isnan(pvalue_display)] = 1.0
    
    im2 = ax2.imshow(pvalue_display, cmap='RdYlGn_r', vmin=0, vmax=0.05, aspect='auto')
    
    # Add text annotations for p-values
    for i in range(len(precip_seasons)):
        for j in range(len(sm_seasons)):
            if not np.isnan(pvalue_matrix[i, j]):
                p_val = pvalue_matrix[i, j]
                
                # Determine significance marker
                if p_val < 0.001:
                    sig = "***"
                elif p_val < 0.01:
                    sig = "**"
                elif p_val < 0.05:
                    sig = "*"
                else:
                    sig = "ns"
                
                text_color = 'white' if p_val < 0.05 else 'black'
                
                ax2.text(j, i, f'p={p_val:.3f}\n{sig}',
                        ha='center', va='center', fontsize=9, fontweight='bold',
                        color=text_color)
    
    ax2.set_xticks(range(len(sm_seasons)))
    ax2.set_xticklabels(sm_seasons)
    ax2.set_yticks(range(len(precip_seasons)))
    ax2.set_yticklabels(precip_seasons)
    ax2.set_xlabel('SM Change Season', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Precipitation Change Season', fontsize=12, fontweight='bold')
    ax2.set_title('P-values (Significance)', fontsize=13, fontweight='bold')
    
    # Add colorbar
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('P-value', fontsize=11)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, 'test_seasonal_precip_sm_all_combos.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nFigure saved to: {output_file}")
    
    # Find strongest correlations
    print("\n=== Strongest Correlations ===")
    correlations_list = []
    for i, pr_season in enumerate(precip_seasons):
        for j, sm_season in enumerate(sm_seasons):
            if not np.isnan(correlation_matrix[i, j]):
                correlations_list.append({
                    'precip_season': pr_season,
                    'sm_season': sm_season,
                    'r': correlation_matrix[i, j],
                    'p': pvalue_matrix[i, j],
                    'n': n_matrix[i, j]
                })
    
    correlations_list.sort(key=lambda x: abs(x['r']), reverse=True)
    
    print("\nTop 5 strongest correlations:")
    for i, corr in enumerate(correlations_list[:5], 1):
        sig = "***" if corr['p'] < 0.001 else "**" if corr['p'] < 0.01 else "*" if corr['p'] < 0.05 else "ns"
        print(f"{i}. {corr['precip_season']} precip vs {corr['sm_season']} SM: R={corr['r']:.3f}, p={corr['p']:.3f} {sig}, n={corr['n']}")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()

