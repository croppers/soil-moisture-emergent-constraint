#!/usr/bin/env python3
"""
Investigate how runoff ratio change (mrro/pr) vs SM change correlation compares across seasons.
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
RUNOFF_DATA_DIR = 'data/cmip6_mrro'
PRECIP_DATA_DIR = 'data/model_data/pr'
OUTPUT_DIR = 'output/figures'

# Regional bounds
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)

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
        spatial_dims = [d for d in processed_da.dims if d not in ['time', 'month', 'bnds', 'lev']]
        
    try:
        return selected_region.mean(dim=spatial_dims, skipna=True)
    except:
        return None

def get_seasonal_runoff_ratio_change(model_name):
    """Get seasonal and annual runoff ratio change (mrro/pr) for a single model."""
    runoff_path = Path(RUNOFF_DATA_DIR)
    precip_path = Path(PRECIP_DATA_DIR)
    
    # Find runoff files
    runoff_all_nc = list(runoff_path.rglob('*.nc'))
    runoff_hist_files = []
    runoff_fut_files = []
    
    for f in runoff_all_nc:
        if 'mrro_Lmon_' in f.name and model_name.lower() in f.name.lower():
            if 'historical' in f.name:
                runoff_hist_files.append(f)
            elif 'ssp370' in f.name:
                runoff_fut_files.append(f)
    
    # Find precipitation files
    precip_all_nc = list(precip_path.rglob('*.nc'))
    precip_hist_files = []
    precip_fut_files = []
    
    for f in precip_all_nc:
        if 'pr_Amon_' in f.name and model_name.lower() in f.name.lower():
            if 'historical' in f.name:
                precip_hist_files.append(f)
            elif 'ssp370' in f.name:
                precip_fut_files.append(f)
    
    if not runoff_hist_files or not runoff_fut_files or not precip_hist_files or not precip_fut_files:
        return None
    
    try:
        # Load historical runoff
        runoff_hist_datasets = []
        for f in sorted(runoff_hist_files):
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'mrro' in ds.data_vars: runoff_hist_datasets.append(ds['mrro'])
                ds.close()
            except: continue
        if not runoff_hist_datasets: return None
        runoff_hist_data = xr.concat(runoff_hist_datasets, dim='time').sortby('time')
        runoff_hist_data = runoff_hist_data.sel(time=(runoff_hist_data['time.year'] >= 1980) & (runoff_hist_data['time.year'] <= 2014))
        
        # Load future runoff
        runoff_fut_datasets = []
        for f in sorted(runoff_fut_files):
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'mrro' in ds.data_vars: runoff_fut_datasets.append(ds['mrro'])
                ds.close()
            except: continue
        if not runoff_fut_datasets: return None
        runoff_fut_data = xr.concat(runoff_fut_datasets, dim='time').sortby('time')
        runoff_fut_data = runoff_fut_data.sel(time=(runoff_fut_data['time.year'] >= 2070) & (runoff_fut_data['time.year'] <= 2099))
        
        # Load historical precipitation
        precip_hist_datasets = []
        for f in sorted(precip_hist_files):
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars: precip_hist_datasets.append(ds['pr'])
                ds.close()
            except: continue
        if not precip_hist_datasets: return None
        precip_hist_data = xr.concat(precip_hist_datasets, dim='time').sortby('time')
        precip_hist_data = precip_hist_data.sel(time=(precip_hist_data['time.year'] >= 1980) & (precip_hist_data['time.year'] <= 2014))
        
        # Load future precipitation
        precip_fut_datasets = []
        for f in sorted(precip_fut_files):
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars: precip_fut_datasets.append(ds['pr'])
                ds.close()
            except: continue
        if not precip_fut_datasets: return None
        precip_fut_data = xr.concat(precip_fut_datasets, dim='time').sortby('time')
        precip_fut_data = precip_fut_data.sel(time=(precip_fut_data['time.year'] >= 2070) & (precip_fut_data['time.year'] <= 2099))
        
        # Calculate regional means
        runoff_hist_regional = get_regional_mean_series(runoff_hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        runoff_fut_regional = get_regional_mean_series(runoff_fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        precip_hist_regional = get_regional_mean_series(precip_hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        precip_fut_regional = get_regional_mean_series(precip_fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if (runoff_hist_regional is None or runoff_fut_regional is None or 
            precip_hist_regional is None or precip_fut_regional is None):
            return None
        
        # Convert units - both are typically in kg m-2 s-1, convert to mm/day
        # 1 kg m-2 s-1 = 86400 mm/day
        runoff_hist_mean = float(runoff_hist_regional.mean().item())
        runoff_scale = 86400 if runoff_hist_mean < 0.01 else 1.0
        
        precip_hist_mean = float(precip_hist_regional.mean().item())
        precip_scale = 86400 if precip_hist_mean < 0.01 else 1.0
        
        # Calculate runoff ratio (mrro/pr) for historical and future
        # Need to align time dimensions
        runoff_hist_scaled = runoff_hist_regional * runoff_scale
        runoff_fut_scaled = runoff_fut_regional * runoff_scale
        precip_hist_scaled = precip_hist_regional * precip_scale
        precip_fut_scaled = precip_fut_regional * precip_scale
        
        changes = {}
        
        # Seasonal changes
        for season, months in SEASONS.items():
            # Historical
            runoff_h_seas = runoff_hist_scaled.sel(time=runoff_hist_scaled['time.month'].isin(months))
            precip_h_seas = precip_hist_scaled.sel(time=precip_hist_scaled['time.month'].isin(months))
            
            # Future
            runoff_f_seas = runoff_fut_scaled.sel(time=runoff_fut_scaled['time.month'].isin(months))
            precip_f_seas = precip_fut_scaled.sel(time=precip_fut_scaled['time.month'].isin(months))
            
            if (runoff_h_seas.size > 0 and precip_h_seas.size > 0 and 
                runoff_f_seas.size > 0 and precip_f_seas.size > 0):
                
                # Calculate mean runoff ratio for each period
                h_runoff_mean = float(runoff_h_seas.mean().item())
                h_precip_mean = float(precip_h_seas.mean().item())
                f_runoff_mean = float(runoff_f_seas.mean().item())
                f_precip_mean = float(precip_f_seas.mean().item())
                
                if h_precip_mean > 0:
                    h_ratio = h_runoff_mean / h_precip_mean
                    f_ratio = f_runoff_mean / f_precip_mean
                    # Change in ratio (absolute change)
                    changes[season] = f_ratio - h_ratio
        
        # Annual change
        h_runoff_annual = float(runoff_hist_scaled.mean().item())
        h_precip_annual = float(precip_hist_scaled.mean().item())
        f_runoff_annual = float(runoff_fut_scaled.mean().item())
        f_precip_annual = float(precip_fut_scaled.mean().item())
        
        if h_precip_annual > 0:
            h_ratio_annual = h_runoff_annual / h_precip_annual
            f_ratio_annual = f_runoff_annual / f_precip_annual
            changes['Annual'] = f_ratio_annual - h_ratio_annual
        
        return changes
        
    except Exception as e:
        print(f"Error processing {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None

def get_seasonal_sm_change_data():
    """Get seasonal and annual soil moisture change data (CMIP6 only)."""
    sm_data = {}
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
            
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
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
                                
                                # Seasonal changes
                                for season, months in SEASONS.items():
                                    h_seas = h_data.sel(time=h_data['time.month'].isin(months))
                                    f_seas = f_data.sel(time=f_data['time.month'].isin(months))
                                    
                                    if h_seas.size > 0 and f_seas.size > 0:
                                        h_mean = float(h_seas.mean().item())
                                        f_mean = float(f_seas.mean().item())
                                        if h_mean != 0:
                                            changes[season] = ((f_mean - h_mean) / h_mean) * 100.0
                                
                                # Annual change
                                h_annual = float(h_data.mean().item())
                                f_annual = float(f_data.mean().item())
                                if h_annual != 0:
                                    changes['Annual'] = ((f_annual - h_annual) / h_annual) * 100.0
                                
                                if changes:
                                    sm_data[model_upper] = changes
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    return sm_data

def main():
    print("=== Investigating Runoff Ratio Change vs SM Change ===\n")
    
    # Get SM Data
    print("Loading CMIP6 SM data...")
    sm_data = get_seasonal_sm_change_data()
    print(f"  Found SM data for {len(sm_data)} models")
    
    # Get Runoff Ratio Data
    all_models_upper = sorted(list(sm_data.keys()))
    print(f"\nProcessing runoff ratio for {len(all_models_upper)} models...")
    
    plot_data = []
    
    for model_upper in all_models_upper:
        ratio_changes = get_seasonal_runoff_ratio_change(model_upper)
        if ratio_changes:
            sm_changes = sm_data[model_upper]
            row = {'model': model_upper}
            for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if season in ratio_changes and season in sm_changes:
                    row[f'RATIO_{season}'] = ratio_changes[season]
                    row[f'SM_{season}'] = sm_changes[season]
            plot_data.append(row)
            
    df = pd.DataFrame(plot_data)
    print(f"\nSuccessfully processed {len(df)} models\n")
    
    if len(df) == 0:
        print("ERROR: No runoff ratio data found!")
        print(f"Please ensure runoff data is in: {RUNOFF_DATA_DIR}")
        print(f"and precipitation data is in: {PRECIP_DATA_DIR}")
        return
    
    # Calculate correlations
    print("=== Correlation Analysis ===\n")
    
    # Annual vs Annual
    combo_data = df[['RATIO_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['RATIO_Annual'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        print(f"Annual Runoff Ratio vs Annual SM: R={r_val:.4f}, p={p_val:.4f}, n={len(combo_data)}")
    
    # Seasonal correlations
    print("\nSeasonal Runoff Ratio vs Seasonal SM (matching seasons):")
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        ratio_col = f'RATIO_{season}'
        sm_col = f'SM_{season}'
        combo_data = df[[ratio_col, sm_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[ratio_col].values
            y_vals = combo_data[sm_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            print(f"  {season} Ratio vs {season} SM: R={r_val:.4f}, p={p_val:.4f}, n={len(combo_data)}")
    
    # Key investigation: Check if seasonal correlations have opposite signs
    print("\n=== Seasonal Correlation Signs ===\n")
    seasonal_corrs = {}
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        ratio_col = f'RATIO_{season}'
        sm_col = f'SM_{season}'
        combo_data = df[[ratio_col, sm_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[ratio_col].values
            y_vals = combo_data[sm_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            seasonal_corrs[season] = {'r': r_val, 'p': p_val, 'slope': slope}
            print(f"{season}: R={r_val:.4f}, slope={slope:.4f}, p={p_val:.4f}")
    
    # Check if there are opposing relationships
    positive_seasons = [s for s, d in seasonal_corrs.items() if d['r'] > 0]
    negative_seasons = [s for s, d in seasonal_corrs.items() if d['r'] < 0]
    print(f"\nPositive correlations: {positive_seasons}")
    print(f"Negative correlations: {negative_seasons}")
    
    # Create diagnostic plots
    print("\n=== Creating Diagnostic Plots ===\n")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot 1: Annual vs Annual scatter
    ax = axes[0, 0]
    combo_data = df[['RATIO_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['RATIO_Annual'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
        ax.set_title(f'Annual Runoff Ratio vs Annual SM\nR={r_val:.3f}, p={p_val:.3f}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Annual Runoff Ratio Change', fontsize=10)
        ax.set_ylabel('Annual SM Change (%)', fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Plot 2-5: Seasonal scatter plots
    for i, season in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
        ax = axes[0, i+1] if i < 2 else axes[1, i-2]
        ratio_col = f'RATIO_{season}'
        sm_col = f'SM_{season}'
        combo_data = df[[ratio_col, sm_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[ratio_col].values
            y_vals = combo_data[sm_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
            ax.set_title(f'{season} Ratio vs {season} SM\nR={r_val:.3f}, p={p_val:.3f}', fontsize=12, fontweight='bold')
            ax.set_xlabel(f'{season} Runoff Ratio Change', fontsize=10)
            ax.set_ylabel(f'{season} SM Change (%)', fontsize=10)
            ax.grid(True, alpha=0.3)
    
    # Plot 6: Seasonal correlation coefficients bar chart
    ax = axes[1, 2]
    seasons = ['DJF', 'MAM', 'JJA', 'SON']
    corr_vals = [seasonal_corrs[s]['r'] for s in seasons]
    colors = ['green' if r > 0 else 'red' for r in corr_vals]
    ax.bar(seasons, corr_vals, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Correlation Coefficient (R)', fontsize=10)
    ax.set_title('Seasonal Runoff Ratio vs SM Correlations', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for i, (season, r_val) in enumerate(zip(seasons, corr_vals)):
        ax.text(i, r_val + (0.05 if r_val > 0 else -0.05), f'{r_val:.3f}', 
                ha='center', va='bottom' if r_val > 0 else 'top', fontsize=9)
    
    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'investigate_runoff_ratio_vs_sm.png')
    plt.savefig(outfile, dpi=300)
    print(f"Saved diagnostic figure to {outfile}")
    
    # Additional analysis: Check if models with large annual changes have different seasonal patterns
    print("\n=== Models with Largest Annual Changes ===\n")
    
    # Top 5 models by absolute annual ratio change
    df_sorted = df.sort_values('RATIO_Annual', key=abs, ascending=False)
    print("Top 5 models by absolute annual runoff ratio change:")
    for idx, row in df_sorted.head(5).iterrows():
        print(f"\n  {row['model']}:")
        print(f"    Annual Ratio: {row['RATIO_Annual']:.4f}")
        print(f"    Annual SM: {row['SM_Annual']:.4f}%")
        for season in ['DJF', 'MAM', 'JJA', 'SON']:
            ratio_col = f'RATIO_{season}'
            sm_col = f'SM_{season}'
            if pd.notna(row[ratio_col]) and pd.notna(row[sm_col]):
                print(f"    {season}: Ratio={row[ratio_col]:.4f}, SM={row[sm_col]:.4f}%")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()










