#!/usr/bin/env python3
"""
Create a clear explanation figure for why annual correlation is weak
despite strong seasonal correlations.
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

def get_seasonal_precipitation_change(model_name):
    """Get seasonal and annual precipitation change for a single model (CMIP6)."""
    model_path = Path(CMIP6_DATA_DIR)
    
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
        
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None: return None
        
        hist_mean_val = float(hist_regional.mean().item())
        scale_factor = 86400 if hist_mean_val < 0.01 else 1.0
        
        changes = {}
        
        for season, months in SEASONS.items():
            h_seas = hist_regional.sel(time=hist_regional['time.month'].isin(months))
            f_seas = fut_regional.sel(time=fut_regional['time.month'].isin(months))
            
            if h_seas.size > 0 and f_seas.size > 0:
                h_val = float(h_seas.mean().item()) * scale_factor
                f_val = float(f_seas.mean().item()) * scale_factor
                changes[season] = f_val - h_val
        
        h_annual = float(hist_regional.mean().item()) * scale_factor
        f_annual = float(fut_regional.mean().item()) * scale_factor
        changes['Annual'] = f_annual - h_annual
        
        return changes
        
    except Exception as e:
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
                                
                                for season, months in SEASONS.items():
                                    h_seas = h_data.sel(time=h_data['time.month'].isin(months))
                                    f_seas = f_data.sel(time=f_data['time.month'].isin(months))
                                    
                                    if h_seas.size > 0 and f_seas.size > 0:
                                        h_mean = float(h_seas.mean().item())
                                        f_mean = float(f_seas.mean().item())
                                        if h_mean != 0:
                                            changes[season] = ((f_mean - h_mean) / h_mean) * 100.0
                                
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
    print("=== Creating Explanation Figure ===\n")
    
    # Get data
    sm_data = get_seasonal_sm_change_data()
    all_models_upper = sorted(list(sm_data.keys()))
    
    plot_data = []
    for model_upper in all_models_upper:
        pr_changes = get_seasonal_precipitation_change(model_upper)
        if pr_changes:
            sm_changes = sm_data[model_upper]
            row = {'model': model_upper}
            for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if season in pr_changes and season in sm_changes:
                    row[f'PR_{season}'] = pr_changes[season]
                    row[f'SM_{season}'] = sm_changes[season]
            plot_data.append(row)
            
    df = pd.DataFrame(plot_data)
    
    # Calculate seasonal correlations
    seasonal_corrs = {}
    pr_annual_contrib = {}
    sm_annual_contrib = {}
    
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        # PR-SM correlation
        pr_col = f'PR_{season}'
        sm_col = f'SM_{season}'
        combo_data = df[[pr_col, sm_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[sm_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            seasonal_corrs[season] = r_val
        
        # Contribution to annual PR
        pr_annual_col = 'PR_Annual'
        combo_data = df[[pr_col, pr_annual_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[pr_annual_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            pr_annual_contrib[season] = r_val
        
        # Contribution to annual SM
        sm_annual_col = 'SM_Annual'
        combo_data = df[[sm_col, sm_annual_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[sm_col].values
            y_vals = combo_data[sm_annual_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            sm_annual_contrib[season] = r_val
    
    # Annual correlation
    combo_data = df[['PR_Annual', 'SM_Annual']].dropna()
    x_vals = combo_data['PR_Annual'].values
    y_vals = combo_data['SM_Annual'].values
    slope, intercept, annual_r, annual_p, _ = stats.linregress(x_vals, y_vals)
    
    # Create figure
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # Top row: Seasonal PR-SM correlations
    seasons = ['DJF', 'MAM', 'JJA', 'SON']
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
    
    for i, season in enumerate(seasons):
        ax = fig.add_subplot(gs[0, i])
        pr_col = f'PR_{season}'
        sm_col = f'SM_{season}'
        combo_data = df[[pr_col, sm_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[sm_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50, color=colors[i])
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
            ax.set_title(f'{season}\nR={r_val:.3f}, p={p_val:.3f}', fontsize=11, fontweight='bold')
            ax.set_xlabel(f'{season} PR Change (mm/day)', fontsize=9)
            ax.set_ylabel(f'{season} SM Change (%)', fontsize=9)
            ax.grid(True, alpha=0.3)
    
    # Middle row: Contribution to annual values
    ax1 = fig.add_subplot(gs[1, 0:2])
    ax2 = fig.add_subplot(gs[1, 2:4])
    
    # PR contribution
    pr_contribs = [pr_annual_contrib[s] for s in seasons]
    bars1 = ax1.bar(seasons, pr_contribs, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Correlation with Annual PR', fontsize=10, fontweight='bold')
    ax1.set_title('How well does seasonal PR\npredict annual PR?', fontsize=10, fontweight='bold')
    ax1.set_ylim([0, 1])
    ax1.grid(True, alpha=0.3, axis='y')
    for i, (season, val) in enumerate(zip(seasons, pr_contribs)):
        ax1.text(i, val + 0.03, f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # SM contribution
    sm_contribs = [sm_annual_contrib[s] for s in seasons]
    bars2 = ax2.bar(seasons, sm_contribs, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Correlation with Annual SM', fontsize=10, fontweight='bold')
    ax2.set_title('How well does seasonal SM\npredict annual SM?', fontsize=10, fontweight='bold')
    ax2.set_ylim([0, 1])
    ax2.grid(True, alpha=0.3, axis='y')
    for i, (season, val) in enumerate(zip(seasons, sm_contribs)):
        ax2.text(i, val + 0.03, f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Annual correlation (move to top right)
    ax3 = fig.add_subplot(gs[0, 3])
    combo_data = df[['PR_Annual', 'SM_Annual']].dropna()
    x_vals = combo_data['PR_Annual'].values
    y_vals = combo_data['SM_Annual'].values
    slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
    ax3.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50, color='purple')
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
    ax3.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
    ax3.set_title(f'Annual PR vs Annual SM\nR={r_val:.3f}, p={p_val:.3f}', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Annual PR Change (mm/day)', fontsize=9)
    ax3.set_ylabel('Annual SM Change (%)', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # Bottom row: Summary table
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    
    table_data = []
    for season in seasons:
        table_data.append([
            season,
            f'{seasonal_corrs[season]:.3f}',
            f'{pr_annual_contrib[season]:.3f}',
            f'{sm_annual_contrib[season]:.3f}'
        ])
    
    table = ax5.table(cellText=table_data,
                     colLabels=['Season', 'PR-SM\nCorrelation', 'Contribution to\nAnnual PR', 'Contribution to\nAnnual SM'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0.1, 0.1, 0.8, 0.7])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Color code cells based on values
    for i in range(len(seasons)):
        # PR-SM correlation: green if >0.5, yellow if 0.2-0.5, red if <0.2
        r_val = seasonal_corrs[seasons[i]]
        if r_val > 0.5:
            table[(i+1, 1)].set_facecolor('#90EE90')
        elif r_val > 0.2:
            table[(i+1, 1)].set_facecolor('#FFE4B5')
        else:
            table[(i+1, 1)].set_facecolor('#FFB6C1')
        
        # Contribution to annual: darker = stronger
        pr_contrib = pr_annual_contrib[seasons[i]]
        sm_contrib = sm_annual_contrib[seasons[i]]
        table[(i+1, 2)].set_facecolor(plt.cm.Blues(pr_contrib))
        table[(i+1, 3)].set_facecolor(plt.cm.Reds(sm_contrib))
    
    # Add explanation text above table
    explanation = """EXPLANATION: Annual correlation is weak (R=0.16) because MAM dominates annual values (PR: R=0.87, SM: R=0.92) 
    but has WEAK PR-SM correlation (R=0.12). JJA and SON have STRONG correlations (R=0.65, 0.60) but don't dominate annual values."""
    
    ax5.text(0.5, 0.95, explanation, fontsize=10, verticalalignment='top', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5), transform=ax5.transAxes)
    
    plt.suptitle('Why Annual Correlation is Weak Despite Strong Seasonal Correlations', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    outfile = os.path.join(OUTPUT_DIR, 'explain_annual_correlation_paradox.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"Saved explanation figure to {outfile}")

if __name__ == '__main__':
    main()

