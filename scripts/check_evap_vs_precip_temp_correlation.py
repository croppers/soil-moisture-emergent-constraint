#!/usr/bin/env python3
"""
Check if evaporation change is correlated with precipitation change or temperature change.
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
from investigate_annual_vs_seasonal_correlation_tas import get_seasonal_temperature_change

# Configuration
OUTPUT_DIR = 'output/figures'

# Season definitions
SEASONS = ['DJF', 'MAM', 'JJA', 'SON', 'Annual']

def get_all_models():
    """Get list of all available models from SM data."""
    import xarray as xr
    models = set()
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    hist_models = {str(m).upper(): m for m in ds_hist.model.values}
                    fut_models = {str(m).upper(): m for m in ds_fut.model.values}
                    models = set(hist_models.keys()) & set(fut_models.keys())
    except Exception as e:
        print(f"Error loading model list: {e}")
    return sorted(list(models))

def main():
    print("=== Evaporation Change vs Precipitation/Temperature Change Correlation ===\n")
    
    # Get all models
    all_models = get_all_models()
    print(f"Found {len(all_models)} models\n")
    
    # Collect data
    print("Collecting data for all models...")
    plot_data = []
    
    for model_upper in all_models:
        row = {'model': model_upper}
        
        # Get evaporation change
        evap_changes = get_seasonal_evaporation_change(model_upper)
        if evap_changes:
            for season in SEASONS:
                if season in evap_changes:
                    row[f'EVAP_{season}'] = evap_changes[season]
        
        # Get precipitation change
        pr_changes = get_seasonal_precipitation_change(model_upper)
        if pr_changes:
            for season in SEASONS:
                if season in pr_changes:
                    row[f'PR_{season}'] = pr_changes[season]
        
        # Get temperature change
        tas_changes = get_seasonal_temperature_change(model_upper)
        if tas_changes:
            for season in SEASONS:
                if season in tas_changes:
                    row[f'TAS_{season}'] = tas_changes[season]
        
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    print(f"Successfully processed data for {len(df)} models\n")
    
    if len(df) == 0:
        print("ERROR: No data found!")
        return
    
    # Calculate correlations
    print("=== Correlation Analysis ===\n")
    
    # Annual correlations
    print("ANNUAL CORRELATIONS:")
    print("-" * 60)
    
    # Evap vs Precip (Annual)
    combo_data = df[['EVAP_Annual', 'PR_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['PR_Annual'].values
        y_vals = combo_data['EVAP_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        print(f"Evap Change vs Precip Change (Annual):")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        if p_val < 0.05:
            print(f"  → Statistically significant (p < 0.05)")
        else:
            print(f"  → NOT statistically significant (p >= 0.05)")
        print(f"  Slope: {slope:.4f} mm/day per mm/day")
        print()
    else:
        print("Evap Change vs Precip Change (Annual): Insufficient data")
        print()
    
    # Evap vs Temp (Annual)
    combo_data = df[['EVAP_Annual', 'TAS_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['TAS_Annual'].values
        y_vals = combo_data['EVAP_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        print(f"Evap Change vs Temp Change (Annual):")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        if p_val < 0.05:
            print(f"  → Statistically significant (p < 0.05)")
        else:
            print(f"  → NOT statistically significant (p >= 0.05)")
        print(f"  Slope: {slope:.4f} mm/day per °C")
        print()
    else:
        print("Evap Change vs Temp Change (Annual): Insufficient data")
        print()
    
    # Seasonal correlations
    print("\nSEASONAL CORRELATIONS:")
    print("-" * 60)
    
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        print(f"\n{season}:")
        
        # Evap vs Precip
        evap_col = f'EVAP_{season}'
        pr_col = f'PR_{season}'
        combo_data = df[[evap_col, pr_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[evap_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  Evap vs Precip: R = {r_val:.4f}{sig_str}, p = {p_val:.4f}, n = {len(combo_data)}")
        else:
            print(f"  Evap vs Precip: Insufficient data")
        
        # Evap vs Temp
        tas_col = f'TAS_{season}'
        combo_data = df[[evap_col, tas_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[tas_col].values
            y_vals = combo_data[evap_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  Evap vs Temp:   R = {r_val:.4f}{sig_str}, p = {p_val:.4f}, n = {len(combo_data)}")
        else:
            print(f"  Evap vs Temp:   Insufficient data")
    
    # Create visualization
    print("\n=== Creating Visualization ===\n")
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    
    # Row 1: Evap vs Precip
    # Annual
    ax = axes[0, 0]
    combo_data = df[['EVAP_Annual', 'PR_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['PR_Annual'].values
        y_vals = combo_data['EVAP_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Annual: Evap vs Precip\nR={r_val:.3f} ({sig_str}), p={p_val:.3f}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Precipitation Change (mm/day)', fontsize=10)
        ax.set_ylabel('Evaporation Change (mm/day)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Seasonal Evap vs Precip
    for i, season in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
        ax = axes[0, i+1]
        evap_col = f'EVAP_{season}'
        pr_col = f'PR_{season}'
        combo_data = df[[evap_col, pr_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[evap_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
            sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            ax.set_title(f'{season}: Evap vs Precip\nR={r_val:.3f} ({sig_str})', 
                        fontsize=12, fontweight='bold')
            ax.set_xlabel('Precipitation Change (mm/day)', fontsize=10)
            ax.set_ylabel('Evaporation Change (mm/day)', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
            ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Row 2: Evap vs Temp
    # Annual
    ax = axes[1, 0]
    combo_data = df[['EVAP_Annual', 'TAS_Annual']].dropna()
    if len(combo_data) >= 2:
        x_vals = combo_data['TAS_Annual'].values
        y_vals = combo_data['EVAP_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Annual: Evap vs Temp\nR={r_val:.3f} ({sig_str}), p={p_val:.3f}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Temperature Change (°C)', fontsize=10)
        ax.set_ylabel('Evaporation Change (mm/day)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Seasonal Evap vs Temp
    for i, season in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
        ax = axes[1, i+1]
        evap_col = f'EVAP_{season}'
        tas_col = f'TAS_{season}'
        combo_data = df[[evap_col, tas_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[tas_col].values
            y_vals = combo_data[evap_col].values
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=50)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
            sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            ax.set_title(f'{season}: Evap vs Temp\nR={r_val:.3f} ({sig_str})', 
                        fontsize=12, fontweight='bold')
            ax.set_xlabel('Temperature Change (°C)', fontsize=10)
            ax.set_ylabel('Evaporation Change (mm/day)', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
            ax.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'evap_vs_precip_temp_correlation.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"Saved figure to {outfile}")
    
    # Summary table
    print("\n=== Summary Table ===\n")
    summary_data = []
    
    for season in SEASONS:
        evap_col = f'EVAP_{season}'
        
        # Evap vs Precip
        pr_col = f'PR_{season}'
        combo_data = df[[evap_col, pr_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[pr_col].values
            y_vals = combo_data[evap_col].values
            r_val, p_val = stats.pearsonr(x_vals, y_vals)
            summary_data.append({
                'Season': season,
                'Comparison': 'Evap vs Precip',
                'R': r_val,
                'p': p_val,
                'n': len(combo_data),
                'Significant': 'Yes' if p_val < 0.05 else 'No'
            })
        
        # Evap vs Temp
        tas_col = f'TAS_{season}'
        combo_data = df[[evap_col, tas_col]].dropna()
        if len(combo_data) >= 2:
            x_vals = combo_data[tas_col].values
            y_vals = combo_data[evap_col].values
            r_val, p_val = stats.pearsonr(x_vals, y_vals)
            summary_data.append({
                'Season': season,
                'Comparison': 'Evap vs Temp',
                'R': r_val,
                'p': p_val,
                'n': len(combo_data),
                'Significant': 'Yes' if p_val < 0.05 else 'No'
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()

