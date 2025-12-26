#!/usr/bin/env python3
"""
Deep dive: Why is annual correlation weak when seasonal correlations are strong?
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
    print("=== Deep Dive: Why is Annual Correlation Weak? ===\n")
    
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
    print(f"Processed {len(df)} models\n")
    
    # Key insight: Annual is a weighted average of seasons
    # But the correlation depends on how seasonal changes combine
    
    print("=== Hypothesis: Seasonal Contributions to Annual ===\n")
    
    # Calculate seasonal correlations
    seasonal_corrs = {}
    seasonal_slopes = {}
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        pr_col = f'PR_{season}'
        sm_col = f'SM_{season}'
        combo_data = df[[pr_col, sm_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[sm_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            seasonal_corrs[season] = r_val
            seasonal_slopes[season] = slope
            print(f"{season}: R={r_val:.4f}, slope={slope:.4f}")
    
    # Check: How much does each season contribute to annual PR and SM?
    print("\n=== Seasonal Contributions to Annual Values ===\n")
    
    # Season weights (approximate days per season / 365)
    season_weights = {'DJF': 90/365, 'MAM': 92/365, 'JJA': 92/365, 'SON': 91/365}
    
    # For each model, calculate what fraction of annual PR change comes from each season
    print("Fraction of annual PR change variance explained by each season:")
    pr_variance_by_season = {}
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        pr_col = f'PR_{season}'
        annual_col = 'PR_Annual'
        combo_data = df[[pr_col, annual_col]].dropna()
        if len(combo_data) >= 2:
            # Calculate how well seasonal PR predicts annual PR
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[annual_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            pr_variance_by_season[season] = r_val**2
            print(f"  {season}: R²={r_val**2:.4f} (R={r_val:.4f})")
    
    print("\nFraction of annual SM change variance explained by each season:")
    sm_variance_by_season = {}
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        sm_col = f'SM_{season}'
        annual_col = 'SM_Annual'
        combo_data = df[[sm_col, annual_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[sm_col].values
            y_vals = combo_data[annual_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            sm_variance_by_season[season] = r_val**2
            print(f"  {season}: R²={r_val**2:.4f} (R={r_val:.4f})")
    
    # Key insight: Check if seasons with strong PR-SM correlations
    # are also the seasons that dominate annual values
    print("\n=== Do Strong Seasonal Correlations Drive Annual? ===\n")
    
    # Calculate correlation between seasonal PR-SM correlation strength
    # and how much that season contributes to annual
    print("Seasonal PR-SM correlation vs. contribution to annual:")
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        pr_sm_corr = seasonal_corrs[season]
        pr_annual_contrib = pr_variance_by_season.get(season, 0)
        sm_annual_contrib = sm_variance_by_season.get(season, 0)
        print(f"  {season}: PR-SM R={pr_sm_corr:.4f}, PR→Annual R²={pr_annual_contrib:.4f}, SM→Annual R²={sm_annual_contrib:.4f}")
    
    # The key question: If JJA has strong PR-SM correlation (R=0.65)
    # but JJA doesn't dominate annual values, then annual correlation will be weak
    
    # Check: What if we reconstruct annual from only the strongly correlated seasons?
    print("\n=== Reconstructing Annual from Strong Seasons Only ===\n")
    
    # Use only JJA and SON (strong correlations)
    strong_seasons = ['JJA', 'SON']
    weak_seasons = ['DJF', 'MAM']
    
    # Calculate weighted average using only strong seasons
    df['PR_Annual_Strong'] = 0
    df['SM_Annual_Strong'] = 0
    total_weight = 0
    for season in strong_seasons:
        weight = season_weights[season]
        df['PR_Annual_Strong'] += df[f'PR_{season}'] * weight
        df['SM_Annual_Strong'] += df[f'SM_{season}'] * weight
        total_weight += weight
    
    # Normalize (though this isn't perfect since we're missing DJF and MAM)
    # Actually, let's just use JJA and SON directly and see their correlation
    
    # Compare: Annual vs reconstructed from strong seasons
    combo_data = df[['PR_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['PR_Annual'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        print(f"Actual Annual PR vs Annual SM: R={r_val:.4f}, p={p_val:.4f}")
    
    # What if we use a weighted combination based on correlation strength?
    # Weight each season by its PR-SM correlation strength
    print("\n=== Weighted Annual Based on Seasonal Correlation Strength ===\n")
    
    # Normalize seasonal correlations to use as weights
    corr_weights = {s: max(0, seasonal_corrs[s]) for s in ['DJF', 'MAM', 'JJA', 'SON']}
    total_corr_weight = sum(corr_weights.values())
    corr_weights = {s: w/total_corr_weight for s, w in corr_weights.items()}
    
    df['PR_Annual_Weighted'] = 0
    df['SM_Annual_Weighted'] = 0
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        df['PR_Annual_Weighted'] += df[f'PR_{season}'] * corr_weights[season]
        df['SM_Annual_Weighted'] += df[f'SM_{season}'] * corr_weights[season]
    
    combo_data = df[['PR_Annual_Weighted', 'SM_Annual_Weighted']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['PR_Annual_Weighted'].values
        y_vals = combo_data['SM_Annual_Weighted'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        print(f"Weighted Annual (by corr strength) PR vs SM: R={r_val:.4f}, p={p_val:.4f}")
        print(f"  Weights: {corr_weights}")
    
    # Final insight: Check if models with large annual changes
    # have their changes concentrated in seasons with weak correlations
    print("\n=== Do Models with Large Annual Changes Use Weak Seasons? ===\n")
    
    # Split models into high and low annual PR change
    df['Abs_Annual_PR'] = df['PR_Annual'].abs()
    median_annual_pr = df['Abs_Annual_PR'].median()
    
    high_pr_models = df[df['Abs_Annual_PR'] > median_annual_pr]
    low_pr_models = df[df['Abs_Annual_PR'] <= median_annual_pr]
    
    print(f"Models with high annual PR change (>{median_annual_pr:.4f} mm/day):")
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        pr_col = f'PR_{season}'
        avg_change = high_pr_models[pr_col].abs().mean()
        print(f"  {season}: avg |change| = {avg_change:.4f}")
    
    print(f"\nModels with low annual PR change (<={median_annual_pr:.4f} mm/day):")
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        pr_col = f'PR_{season}'
        avg_change = low_pr_models[pr_col].abs().mean()
        print(f"  {season}: avg |change| = {avg_change:.4f}")
    
    # Check correlation for high vs low annual PR change groups
    print("\n=== Correlation for High vs Low Annual PR Change Groups ===\n")
    
    for group_name, group_df in [('High Annual PR', high_pr_models), ('Low Annual PR', low_pr_models)]:
        combo_data = group_df[['PR_Annual', 'SM_Annual']].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data['PR_Annual'].values
            y_vals = combo_data['SM_Annual'].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            print(f"{group_name}: R={r_val:.4f}, p={p_val:.4f}, n={len(combo_data)}")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()












