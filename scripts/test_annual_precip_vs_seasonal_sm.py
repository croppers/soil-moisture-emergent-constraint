#!/usr/bin/env python3
"""
Test: Annual precipitation change vs all seasons of SM change
Shows how correlation varies by SM season.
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

def get_annual_precipitation_change(model_name):
    """Get annual precipitation change for a single model."""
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
        fut_data = fut_data.sel(time=(fut_data['time.year'] >= 2070) & 
                               (fut_data['time.year'] <= 2099))
        
        # Calculate regional means
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None:
            return None
        
        # Calculate annual mean change
        hist_annual_mean = float(hist_regional.mean(dim='time', skipna=True).item())
        fut_annual_mean = float(fut_regional.mean(dim='time', skipna=True).item())
        
        # Convert from kg/m²/s to mm/day (1 kg/m²/s = 86400 mm/day)
        if hist_annual_mean < 0.01 and fut_annual_mean < 0.01:
            hist_annual_mean_mmday = hist_annual_mean * 86400
            fut_annual_mean_mmday = fut_annual_mean * 86400
        else:
            hist_annual_mean_mmday = hist_annual_mean
            fut_annual_mean_mmday = fut_annual_mean
        
        annual_change = fut_annual_mean_mmday - hist_annual_mean_mmday
        return annual_change
        
    except Exception as e:
        print(f"  Error processing {model_name}: {e}")
        return None

def get_seasonal_sm_change_data(dataset='cmip6'):
    """Get seasonal soil moisture change data from timeseries files."""
    sm_data = {}
    
    try:
        if dataset == 'cmip6':
            hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
            fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        elif dataset == 'wus_d3':
            hist_file = 'data/timeseries_data/wus_d3/regional_timeseries_d01_historical.nc'
            fut_file = 'data/timeseries_data/wus_d3/regional_timeseries_d01_future.nc'
        else:
            return sm_data
        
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

def get_wus_d3_annual_precipitation_change():
    """Get annual precipitation change for WUS-D3 models from CSV file."""
    pr_data = {}
    
    try:
        pr_data_file = 'data/pr_data.csv'
        if os.path.exists(pr_data_file):
            pr_df = pd.read_csv(pr_data_file)
            
            for _, row in pr_df.iterrows():
                model_name = str(row['models']).strip()
                pr_change = row['precipitation_trends_d01']  # Use d01 (45km) data
                
                if pd.notna(pr_change):
                    pr_data[model_name.upper()] = pr_change
    except Exception as e:
        print(f"Error loading WUS-D3 precipitation data: {e}")
        import traceback
        traceback.print_exc()
    
    return pr_data

def analyze_dataset(dataset_name, sm_data, pr_data_func, pr_data_dict=None):
    """Analyze correlations for a given dataset."""
    print(f"\n{'='*60}")
    print(f"=== {dataset_name.upper()} ===")
    print(f"{'='*60}\n")
    
    # Get list of models
    if pr_data_dict is not None:
        # For WUS-D3, use the dictionary
        model_names = sorted([k for k in pr_data_dict.keys() if k in sm_data])
    else:
        # For CMIP6, get from precipitation files
        pr_files = (list(Path(CMIP6_DATA_DIR).glob('pr_Amon_*_historical*.nc')) + 
                    list(Path(CMIP6_DATA_DIR).glob('*/pr_Amon_*_historical*.nc')))
        model_names = set()
        for f in pr_files:
            parts = f.name.split('_')
            if len(parts) >= 3:
                model_name = parts[2]
                model_names.add(model_name)
        model_names = sorted(model_names)
    
    print(f"Processing annual precipitation change for {len(model_names)} models...\n")
    
    # Process each model
    all_data = []
    
    for model_name in model_names:
        # Check if we have SM data for this model
        model_key = model_name.upper() if isinstance(model_name, str) else str(model_name).upper()
        if model_key not in sm_data:
            continue
        
        sm_seasonal_changes = sm_data[model_key]
        
        if pr_data_dict is not None:
            # WUS-D3: get from dictionary
            annual_precip_change = pr_data_dict.get(model_key)
        else:
            # CMIP6: calculate from files
            annual_precip_change = pr_data_func(model_name)
        
        if annual_precip_change is not None and sm_seasonal_changes:
            row = {'model': model_name, 'PR_Annual': annual_precip_change, 'dataset': dataset_name}
            # Add SM changes for all seasons
            for season, change in sm_seasonal_changes.items():
                row[f'SM_{season}'] = change
            all_data.append(row)
            print(f"  ✓ {model_name}: Annual PR change = {annual_precip_change:.4f} mm/day")
    
    if not all_data:
        print("No data available for analysis")
        return None
    
    df = pd.DataFrame(all_data)
    print(f"\nSuccessfully processed {len(df)} models\n")
    
    return df

def main():
    print("=== Annual Precipitation Change vs Seasonal SM Change ===\n")
    
    # Process CMIP6
    print("Loading CMIP6 seasonal soil moisture change data...")
    cmip6_sm_data = get_seasonal_sm_change_data('cmip6')
    print(f"  Found SM data for {len(cmip6_sm_data)} models\n")
    
    cmip6_df = analyze_dataset('CMIP6', cmip6_sm_data, get_annual_precipitation_change)
    
    # Process WUS-D3
    print("\nLoading WUS-D3 seasonal soil moisture change data...")
    wus_sm_data = get_seasonal_sm_change_data('wus_d3')
    print(f"  Found SM data for {len(wus_sm_data)} models\n")
    
    wus_pr_data = get_wus_d3_annual_precipitation_change()
    print(f"  Found PR data for {len(wus_pr_data)} models\n")
    
    wus_df = analyze_dataset('WUS-D3 (45km)', wus_sm_data, None, wus_pr_data)
    
    # Combine datasets
    if cmip6_df is None and wus_df is None:
        print("No data available for analysis")
        return
    elif cmip6_df is None:
        df = wus_df
    elif wus_df is None:
        df = cmip6_df
    else:
        df = pd.concat([cmip6_df, wus_df], ignore_index=True)
    
    print(f"\n{'='*60}")
    print(f"Total models: {len(df)} (CMIP6: {len(cmip6_df) if cmip6_df is not None else 0}, WUS-D3: {len(wus_df) if wus_df is not None else 0})")
    print(f"{'='*60}\n")
    
    # Calculate correlations for each dataset separately
    sm_seasons = sorted(SEASONS.keys()) + ['Annual']
    
    all_correlations = {}
    
    for dataset_name in df['dataset'].unique():
        dataset_df = df[df['dataset'] == dataset_name].copy()
        
        print(f"\n=== {dataset_name}: Correlations ===\n")
        
        correlations = []
        
        for sm_season in sm_seasons:
            sm_col = f'SM_{sm_season}'
            
            if sm_col in dataset_df.columns:
                combo_data = dataset_df[['PR_Annual', sm_col]].dropna()
                if len(combo_data) >= 2:
                    x_vals = combo_data['PR_Annual'].values
                    y_vals = combo_data[sm_col].values
                    slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
                    
                    correlations.append({
                        'SM_Season': sm_season,
                        'R': r_val,
                        'p': p_val,
                        'n': len(combo_data)
                    })
                    
                    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
                    print(f"Annual PR vs {sm_season:5} SM: R={r_val:7.3f}, p={p_val:.4f} {sig:3}, n={len(combo_data)}")
        
        all_correlations[dataset_name] = correlations
    
    print("\n" + "="*60)
    
    # Create scatter plot figure (10 panels: 2 datasets x 5 seasons)
    print("\nCreating scatter plot + bar chart figure...")
    season_order = ['Annual', 'DJF', 'MAM', 'JJA', 'SON']
    season_order = ['Annual', 'DJF', 'MAM', 'JJA', 'SON']
    dataset_order = sorted(all_correlations.keys())
    
    # 3 rows: CMIP6 scatters, WUS-D3 scatters, seasonal bar charts
    fig, axes = plt.subplots(3, len(season_order), figsize=(4 * len(season_order), 15))
    
    # Add overarching column titles
    for j, season in enumerate(season_order):
        axes[0, j].set_title(f'{season} (Annual PR vs SM)', fontsize=12, fontweight='bold')
    
    for i, dataset_name in enumerate(dataset_order):
        dataset_df = df[df['dataset'] == dataset_name]
        
        for j, season in enumerate(season_order):
            ax = axes[i, j]
            sm_col = f'SM_{season}'
            
            if sm_col not in dataset_df.columns:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
                ax.set_axis_off()
                continue
            
            combo_data = dataset_df[['PR_Annual', sm_col]].dropna()
            
            if len(combo_data) < 2:
                ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', fontsize=12)
                ax.set_axis_off()
                continue
            
            x_vals = combo_data['PR_Annual'].values
            y_vals = combo_data[sm_col].values
            
            # Scatter plot
            ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', linewidth=0.8)
            
            # Regression line
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            y_line = slope * x_line + intercept
            ax.plot(x_line, y_line, color='red', linewidth=1.5, linestyle='--')
            
            ax.set_title(f'{dataset_name}\nR={r_val:.2f}, p={p_val:.3f}, n={len(combo_data)}', fontsize=9)
            ax.set_xlabel('Annual PR Change (mm/day)', fontsize=9)
            ax.set_ylabel('SM Change (%)', fontsize=9)
            ax.grid(alpha=0.3, linestyle='--')
    
    # Third row: per-season bar charts comparing datasets
    for j, season in enumerate(season_order):
        ax = axes[2, j]
        season_data = []
        for dataset_name in dataset_order:
            correlations = all_correlations.get(dataset_name, [])
            for corr in correlations:
                if corr['SM_Season'] == season:
                    season_data.append((dataset_name, corr['R'], corr['p']))
                    break
        
        if not season_data:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
            ax.set_axis_off()
            continue
        
        x_pos = np.arange(len(season_data))
        values = [item[1] for item in season_data]
        colors = ['red' if item[2] < 0.05 else 'gray' for item in season_data]
        
        ax.bar(x_pos, values, color=colors, alpha=0.75, edgecolor='black')
        for idx, (dataset_name, r_val, p_val) in enumerate(season_data):
            ax.text(idx, r_val + 0.02 if r_val >= 0 else r_val - 0.05, f'{dataset_name}\np={p_val:.3f}', ha='center', va='bottom' if r_val >= 0 else 'top', fontsize=8)
        
        ax.axhline(y=0, color='black', linewidth=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([item[0] for item in season_data], fontsize=9, rotation=20)
        ax.set_ylabel('R', fontsize=10)
        ax.set_title(f'Comparison: {season}', fontsize=10, fontweight='bold')
        ax.set_ylim([-0.2, 1.2])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    scatter_file = os.path.join(OUTPUT_DIR, 'annual_precip_vs_seasonal_sm_scatter.png')
    plt.savefig(scatter_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Scatter plot figure saved to: {scatter_file}")
    
    # Create bar chart for correlation coefficients (grouped by dataset)
    print("Creating bar chart of correlations...")
    bar_fig, bar_ax = plt.subplots(figsize=(10, 6))
    
    bar_data = []
    for dataset_name, correlations in all_correlations.items():
        for corr in correlations:
            bar_data.append({
                'Dataset': dataset_name,
                'Season': corr['SM_Season'],
                'R': corr['R'],
                'p': corr['p']
            })
    
    bar_df = pd.DataFrame(bar_data)
    bar_df['Season'] = pd.Categorical(bar_df['Season'], categories=season_order, ordered=True)
    bar_df = bar_df.sort_values(['Season', 'Dataset'])
    
    x = np.arange(len(season_order))
    width = 0.35
    
    datasets = bar_df['Dataset'].unique()
    for idx, dataset_name in enumerate(datasets):
        subset = bar_df[bar_df['Dataset'] == dataset_name]
        positions = x - width/2 + idx * width
        colors = ['red' if p < 0.05 else 'gray' for p in subset['p'].values]
        bar_ax.bar(positions, subset['R'].values, width, label=dataset_name, color=colors, alpha=0.7, edgecolor='black')
        
        for pos, r, p in zip(positions, subset['R'].values, subset['p'].values):
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            bar_ax.text(pos, r + 0.02 if r >= 0 else r - 0.05, sig, ha='center', va='bottom' if r >= 0 else 'top', fontsize=9)
    
    bar_ax.set_xticks(x)
    bar_ax.set_xticklabels(season_order, fontsize=11)
    bar_ax.set_ylabel('Correlation Coefficient (R)', fontsize=12, fontweight='bold')
    bar_ax.set_title('Annual Precip Change vs Seasonal SM Change (Pearson R)', fontsize=13, fontweight='bold')
    bar_ax.axhline(y=0, color='black', linewidth=0.8)
    bar_ax.grid(axis='y', alpha=0.3, linestyle='--')
    bar_ax.legend(fontsize=10)
    bar_ax.set_ylim([-0.2, 1.2])
    
    bar_file = os.path.join(OUTPUT_DIR, 'annual_precip_vs_seasonal_sm_bars.png')
    plt.tight_layout()
    plt.savefig(bar_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar chart saved to: {bar_file}")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()

