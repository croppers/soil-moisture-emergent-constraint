#!/usr/bin/env python3
"""
Test: Matching Seasonal precipitation change vs Seasonal SM change
Row 1: CMIP6 vs CMIP6
Row 2: CMIP6 PR vs WUS-D3 SM (since WUS-D3 seasonal PR is unavailable)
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

# Regional bounds
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)

# Time periods
HIST_PERIOD = ('1980-01-01', '2014-12-31')
FUT_PERIOD = ('2070-01-01', '2099-12-31')

# Season definitions
SEASONS = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11]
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
        if np.any(lon_vals > 180):
            lon_vals = ((lon_vals + 180) % 360) - 180
        mask = (
            (lat_vals >= lat_bounds[0]) & (lat_vals <= lat_bounds[1]) &
            (lon_vals >= lon_bounds_180[0]) & (lon_vals <= lon_bounds_180[1])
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
    
    spatial_dims = [d for d in processed_da.dims if d in [actual_lat_coord, actual_lon_coord]]
    if not spatial_dims:
        spatial_dims = [d for d in processed_da.dims if 'time' not in d.lower() and d not in ['month', 'bnds', 'lev']]
        
    try:
        return selected_region.mean(dim=spatial_dims, skipna=True)
    except:
        return None

def get_seasonal_precipitation_change(model_name):
    """Get seasonal precipitation change for a single model (CMIP6)."""
    model_path = Path(CMIP6_DATA_DIR)
    
    # Search recursively in CMIP6_DATA_DIR for matching files
    # Case insensitive search for model name part
    all_nc_files = list(model_path.rglob('*.nc'))
    hist_files = []
    fut_files = []
    
    for f in all_nc_files:
        if 'pr_Amon_' in f.name and model_name.lower() in f.name.lower():
            if 'historical' in f.name:
                hist_files.append(f)
            elif 'ssp370' in f.name:
                fut_files.append(f)
                
    hist_files = sorted(hist_files)
    fut_files = sorted(fut_files)
    
    if not hist_files or not fut_files:
        return None
    
    try:
        # Load historical
        hist_datasets = []
        for f in hist_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars: hist_datasets.append(ds['pr'])
                ds.close()
            except: continue
        if not hist_datasets: return None
        hist_data = xr.concat(hist_datasets, dim='time').sortby('time')
        hist_data = hist_data.sel(time=(hist_data['time.year'] >= 1980) & (hist_data['time.year'] <= 2014))
        
        # Load future
        fut_datasets = []
        for f in fut_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars: fut_datasets.append(ds['pr'])
                ds.close()
            except: continue
        if not fut_datasets: return None
        fut_data = xr.concat(fut_datasets, dim='time').sortby('time')
        fut_data = fut_data.sel(time=(fut_data['time.year'] >= 2070) & (fut_data['time.year'] <= 2099))
        
        # Regional means
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None: return None
        
        # Check units
        hist_mean_val = float(hist_regional.mean().item())
        scale_factor = 86400 if hist_mean_val < 0.01 else 1.0
        
        changes = {}
        
        # Seasonal changes
        for season, months in SEASONS.items():
            h_seas = hist_regional.sel(time=hist_regional['time.month'].isin(months))
            f_seas = fut_regional.sel(time=fut_regional['time.month'].isin(months))
            
            if h_seas.size > 0 and f_seas.size > 0:
                h_val = float(h_seas.mean().item()) * scale_factor
                f_val = float(f_seas.mean().item()) * scale_factor
                changes[season] = f_val - h_val
        
        # Annual change
        h_ann = float(hist_regional.mean().item()) * scale_factor
        f_ann = float(fut_regional.mean().item()) * scale_factor
        changes['Annual'] = f_ann - h_ann
        
        return changes
        
    except Exception as e:
        # print(f"  Error processing {model_name}: {e}")
        return None

def get_seasonal_sm_change_data(dataset='cmip6'):
    """Get seasonal soil moisture change data."""
    sm_data = {}
    try:
        if dataset == 'cmip6':
            hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
            fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        else: # wus_d3
            hist_file = 'data/timeseries_data/wus_d3/regional_timeseries_d01_historical.nc'
            fut_file = 'data/timeseries_data/wus_d3/regional_timeseries_d01_future.nc'
            
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    # Match models (case insensitive)
                    hist_models_orig = ds_hist.model.values
                    fut_models_orig = ds_fut.model.values
                    
                    hist_models_upper = {str(m).upper(): m for m in hist_models_orig}
                    fut_models_upper = {str(m).upper(): m for m in fut_models_orig}
                    
                    common_models = set(hist_models_upper.keys()) & set(fut_models_upper.keys())
                    
                    for model_upper in common_models:
                        try:
                            h_name = hist_models_upper[model_upper]
                            f_name = fut_models_upper[model_upper]
                            
                            hist_ts = ds_hist['regional_mean_sm'].sel(model=h_name)
                            fut_ts = ds_fut['regional_mean_sm'].sel(model=f_name)
                            
                            h_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & (hist_ts['time.year'] <= 2014))
                            f_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & (fut_ts['time.year'] <= 2099))
                            
                            if h_data.size > 0 and f_data.size > 0:
                                changes = {}
                                for season, months in SEASONS.items():
                                    h_seas = h_data.sel(time=h_data['time.month'].isin(months))
                                    f_seas = f_data.sel(time=f_data['time.month'].isin(months))
                                    
                                    if h_seas.size > 0 and f_seas.size > 0:
                                        h_mean = float(h_seas.mean().item())
                                        f_mean = float(f_seas.mean().item())
                                        if h_mean != 0:
                                            changes[season] = ((f_mean - h_mean) / h_mean) * 100.0
                                
                                h_ann = float(h_data.mean().item())
                                f_ann = float(f_data.mean().item())
                                if h_ann != 0:
                                    changes['Annual'] = ((f_ann - h_ann) / h_ann) * 100.0
                                
                                if changes:
                                    # Use original model name (string) as key, or standardized upper case
                                    sm_data[model_upper] = changes
                        except: continue
    except Exception as e:
        print(f"Error loading SM data ({dataset}): {e}")
    return sm_data

def main():
    print("=== Matching Seasonal Precip vs Seasonal SM Analysis ===\n")
    
    # 1. Get CMIP6 SM Data
    print("Loading CMIP6 SM data...")
    cmip6_sm_data = get_seasonal_sm_change_data('cmip6')
    print(f"  Found SM data for {len(cmip6_sm_data)} CMIP6 models")
    
    # 2. Get WUS-D3 SM Data
    print("Loading WUS-D3 SM data...")
    wus_sm_data = get_seasonal_sm_change_data('wus_d3')
    print(f"  Found SM data for {len(wus_sm_data)} WUS-D3 models")
    
    # 3. Get CMIP6 PR Data (for all potential models)
    # We'll just iterate through available SM models and fetch PR on demand, caching if necessary?
    # Or just fetch for the union of models.
    
    all_models_upper = set(cmip6_sm_data.keys()) | set(wus_sm_data.keys())
    pr_data_cache = {}
    
    print(f"\nProcessing precipitation for {len(all_models_upper)} potential models...")
    
    for model_upper in sorted(list(all_models_upper)):
        # Try to find CMIP6 precipitation for this model
        # Convert typical WUS names to standard CMIP names if needed, but simple rglog search in get_seasonal_precipitation_change handles it
        pr_changes = get_seasonal_precipitation_change(model_upper)
        if pr_changes:
            pr_data_cache[model_upper] = pr_changes
            print(f"  ✓ Found PR for {model_upper}")
        else:
            # print(f"  x No PR for {model_upper}")
            pass
            
    # Prepare Plot DataFrames
    cmip6_plot_data = []
    for model, sm in cmip6_sm_data.items():
        if model in pr_data_cache:
            pr = pr_data_cache[model]
            row = {'model': model, 'Dataset': 'CMIP6'}
            for season in ['Annual', 'DJF', 'MAM', 'JJA', 'SON']:
                if season in pr and season in sm:
                    row[f'PR_{season}'] = pr[season]
                    row[f'SM_{season}'] = sm[season]
            cmip6_plot_data.append(row)
            
    wus_plot_data = []
    for model, sm in wus_sm_data.items():
        if model in pr_data_cache:
            pr = pr_data_cache[model]
            row = {'model': model, 'Dataset': 'WUS-D3 (SM) vs CMIP6 (PR)'}
            for season in ['Annual', 'DJF', 'MAM', 'JJA', 'SON']:
                if season in pr and season in sm:
                    row[f'PR_{season}'] = pr[season]
                    row[f'SM_{season}'] = sm[season]
            wus_plot_data.append(row)
            
    df_cmip6 = pd.DataFrame(cmip6_plot_data)
    df_wus = pd.DataFrame(wus_plot_data)
    
    print(f"\nPlotting: {len(df_cmip6)} CMIP6 points, {len(df_wus)} WUS-D3 points")

    # Figure layout: 3 rows (CMIP6, WUS, Bars)
    seasons = ['Annual', 'DJF', 'MAM', 'JJA', 'SON']
    fig, axes = plt.subplots(3, 5, figsize=(20, 15))
    
    all_correlations = []

    # Plot CMIP6 (Row 0)
    for i, season in enumerate(seasons):
        ax = axes[0, i]
        if not df_cmip6.empty:
            pr_col = f'PR_{season}'
            sm_col = f'SM_{season}'
            sub_df = df_cmip6[[pr_col, sm_col]].dropna()
            
            if len(sub_df) >= 2:
                x, y = sub_df[pr_col].values, sub_df[sm_col].values
                slope, intercept, r, p, _ = stats.linregress(x, y)
                all_correlations.append({'Dataset': 'CMIP6', 'Season': season, 'R': r, 'p': p})
                
                ax.scatter(x, y, alpha=0.7, edgecolor='black', label='CMIP6')
                x_line = np.linspace(x.min(), x.max(), 100)
                ax.plot(x_line, slope * x_line + intercept, 'r--')
                ax.set_title(f'CMIP6: {season}\nR={r:.2f}, p={p:.3f}, n={len(x)}', fontsize=10, fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', ha='center')
        else:
            ax.text(0.5, 0.5, 'No Data', ha='center')
            
        ax.set_ylabel('SM Change (%)')
        ax.grid(True, alpha=0.3, linestyle='--')
        if i == 2: ax.set_title(f'CMIP6\n{season}', fontsize=12, fontweight='bold') # Center title? No, stick to per-panel

    # Plot WUS-D3 (Row 1)
    for i, season in enumerate(seasons):
        ax = axes[1, i]
        if not df_wus.empty:
            pr_col = f'PR_{season}'
            sm_col = f'SM_{season}'
            sub_df = df_wus[[pr_col, sm_col]].dropna()
            
            if len(sub_df) >= 2:
                x, y = sub_df[pr_col].values, sub_df[sm_col].values
                slope, intercept, r, p, _ = stats.linregress(x, y)
                all_correlations.append({'Dataset': 'WUS-D3*', 'Season': season, 'R': r, 'p': p})
                
                ax.scatter(x, y, alpha=0.7, edgecolor='black', color='orange', label='WUS-D3')
                x_line = np.linspace(x.min(), x.max(), 100)
                ax.plot(x_line, slope * x_line + intercept, 'r--')
                ax.set_title(f'WUS-D3 (w/ CMIP6 PR): {season}\nR={r:.2f}, p={p:.3f}, n={len(x)}', fontsize=10, fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', ha='center')
        else:
            ax.text(0.5, 0.5, 'No Data', ha='center')
            
        ax.set_xlabel('PR Change (mm/day)')
        ax.set_ylabel('SM Change (%)')
        ax.grid(True, alpha=0.3, linestyle='--')

    # Bar Chart (Row 2 - merged)
    for ax in axes[2, :]: ax.remove()
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.8])
    bar_ax = fig.add_subplot(gs[2])
    
    corr_df = pd.DataFrame(all_correlations)
    if not corr_df.empty:
        x = np.arange(len(seasons))
        width = 0.35
        
        # CMIP6 bars
        cmip6_corr = corr_df[corr_df['Dataset'] == 'CMIP6']
        wus_corr = corr_df[corr_df['Dataset'] == 'WUS-D3*']
        
        # Helper to get values aligned with seasons
        def get_vals(dframe):
            vals = []
            ps = []
            for s in seasons:
                row = dframe[dframe['Season'] == s]
                if not row.empty:
                    vals.append(row.iloc[0]['R'])
                    ps.append(row.iloc[0]['p'])
                else:
                    vals.append(0)
                    ps.append(1.0)
            return vals, ps

        c_vals, c_ps = get_vals(cmip6_corr)
        w_vals, w_ps = get_vals(wus_corr)
        
        rects1 = bar_ax.bar(x - width/2, c_vals, width, label='CMIP6', 
                           color=['blue' if p<0.05 else 'lightblue' for p in c_ps], alpha=0.7, edgecolor='black')
        rects2 = bar_ax.bar(x + width/2, w_vals, width, label='WUS-D3*', 
                           color=['orange' if p<0.05 else 'moccasin' for p in w_ps], alpha=0.7, edgecolor='black')
        
        # Annotate p-values
        for i, (v, p) in enumerate(zip(c_vals, c_ps)):
            if v != 0:
                bar_ax.text(i - width/2, v + 0.05 if v>=0 else v-0.15, f'p={p:.3f}', ha='center', fontsize=9)
                
        for i, (v, p) in enumerate(zip(w_vals, w_ps)):
            if v != 0:
                bar_ax.text(i + width/2, v + 0.05 if v>=0 else v-0.15, f'p={p:.3f}', ha='center', fontsize=9)

        bar_ax.set_xticks(x)
        bar_ax.set_xticklabels(seasons, fontsize=12)
        bar_ax.set_ylabel('Correlation (R)', fontsize=12)
        bar_ax.set_title('Correlation Comparison (*WUS-D3 SM vs CMIP6 PR)', fontsize=14, fontweight='bold')
        bar_ax.legend()
        bar_ax.grid(axis='y', alpha=0.3)
        bar_ax.set_ylim(-0.5, 1.2)
        bar_ax.axhline(0, color='k', linewidth=0.8)
    
    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'matching_seasonal_precip_vs_sm.png')
    plt.savefig(outfile, dpi=300)
    print(f"\nSaved figure to {outfile}")

if __name__ == '__main__':
    main()
