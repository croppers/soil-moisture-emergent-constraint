#!/usr/bin/env python3
"""
Plot 2x2 comparison: Annual evap vs precip, annual evap vs SM, annual precip vs SM, and annual P-E vs SM.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import existing functions
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change

# Configuration
OUTPUT_DIR = 'output/figures'

def get_seasonal_sm_change_data():
    """Get seasonal and annual soil moisture change data (CMIP6 only)."""
    import xarray as xr
    
    SEASONS = {
        'DJF': [12, 1, 2],
        'MAM': [3, 4, 5],
        'JJA': [6, 7, 8],
        'SON': [9, 10, 11]
    }
    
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
    print("=== Plotting Annual Evap, Precip, P-E vs SM Comparison ===\n")
    
    # Get all models from SM data
    sm_data = get_seasonal_sm_change_data()
    all_models = sorted(list(sm_data.keys()))
    print(f"Found {len(all_models)} models\n")
    
    # Collect data
    print("Collecting data for all models...")
    plot_data = []
    
    for model_upper in all_models:
        row = {'model': model_upper}
        
        # Get SM change
        if 'Annual' in sm_data[model_upper]:
            row['SM_Annual'] = sm_data[model_upper]['Annual']
        
        # Get evaporation change
        evap_changes = get_seasonal_evaporation_change(model_upper)
        if evap_changes and 'Annual' in evap_changes:
            row['EVAP_Annual'] = evap_changes['Annual']
        
        # Get precipitation change
        pr_changes = get_seasonal_precipitation_change(model_upper)
        if pr_changes and 'Annual' in pr_changes:
            row['PR_Annual'] = pr_changes['Annual']
        
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    # Calculate P-E (Precipitation minus Evaporation)
    df['P_E_Annual'] = df['PR_Annual'] - df['EVAP_Annual']
    
    print(f"Successfully processed data for {len(df)} models\n")
    
    # Create 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Panel 1: Annual Evap vs Precip
    ax = axes[0, 0]
    combo_data = df[['EVAP_Annual', 'PR_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['PR_Annual'].values
        y_vals = combo_data['EVAP_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=60)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Annual Evap vs Precip\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=13, fontweight='bold')
        ax.set_xlabel('Precipitation Change (mm/day)', fontsize=11)
        ax.set_ylabel('Evaporation Change (mm/day)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Panel 2: Annual Evap vs SM
    ax = axes[0, 1]
    combo_data = df[['EVAP_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['EVAP_Annual'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=60)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Annual Evap vs SM\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=13, fontweight='bold')
        ax.set_xlabel('Evaporation Change (mm/day)', fontsize=11)
        ax.set_ylabel('Soil Moisture Change (%)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Panel 3: Annual Precip vs SM
    ax = axes[1, 0]
    combo_data = df[['PR_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['PR_Annual'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=60)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Annual Precip vs SM\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=13, fontweight='bold')
        ax.set_xlabel('Precipitation Change (mm/day)', fontsize=11)
        ax.set_ylabel('Soil Moisture Change (%)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Panel 4: Annual P-E vs SM
    ax = axes[1, 1]
    combo_data = df[['P_E_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['P_E_Annual'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=60)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Annual P-E vs SM\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=13, fontweight='bold')
        ax.set_xlabel('P-E Change (mm/day)', fontsize=11)
        ax.set_ylabel('Soil Moisture Change (%)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'annual_evap_precip_sm_comparison.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"Saved figure to {outfile}")
    
    # Print correlation summary
    print("\n=== Correlation Summary ===\n")
    
    # Evap vs Precip
    combo_data = df[['EVAP_Annual', 'PR_Annual']].dropna()
    if len(combo_data) >= 2:
        r_val, p_val = stats.pearsonr(combo_data['PR_Annual'].values, combo_data['EVAP_Annual'].values)
        print(f"Annual Evap vs Precip: R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
    
    # Evap vs SM
    combo_data = df[['EVAP_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        r_val, p_val = stats.pearsonr(combo_data['EVAP_Annual'].values, combo_data['SM_Annual'].values)
        print(f"Annual Evap vs SM: R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
    
    # Precip vs SM
    combo_data = df[['PR_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        r_val, p_val = stats.pearsonr(combo_data['PR_Annual'].values, combo_data['SM_Annual'].values)
        print(f"Annual Precip vs SM: R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
    
    # P-E vs SM
    combo_data = df[['P_E_Annual', 'SM_Annual']].dropna()
    if len(combo_data) >= 2:
        r_val, p_val = stats.pearsonr(combo_data['P_E_Annual'].values, combo_data['SM_Annual'].values)
        print(f"Annual P-E vs SM: R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()








