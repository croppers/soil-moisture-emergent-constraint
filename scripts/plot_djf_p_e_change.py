#!/usr/bin/env python3
"""
Plot DJF P-E change vs SM change - the most robust driver for winter soil moisture.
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

# Import existing functions
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change

# Configuration
OUTPUT_DIR = 'output/figures'

def get_sm_data():
    """Get SM change data."""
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
                                # DJF only
                                h_djf = h_data.sel(time=h_data['time.month'].isin([12, 1, 2]))
                                f_djf = f_data.sel(time=f_data['time.month'].isin([12, 1, 2]))
                                
                                if h_djf.size > 0 and f_djf.size > 0:
                                    h_mean = float(h_djf.mean().item())
                                    f_mean = float(f_djf.mean().item())
                                    if h_mean != 0:
                                        sm_data[model_upper] = ((f_mean - h_mean) / h_mean) * 100.0
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    return sm_data

def main():
    print("=== Plotting DJF P-E Change vs SM Change ===\n")
    
    # Load SM data
    sm_data = get_sm_data()
    all_models = sorted(list(sm_data.keys()))
    
    print(f"Loading data for {len(all_models)} models...")
    
    # Load P and E data
    plot_data = []
    
    for model in all_models:
        row = {'model': model, 'SM_DJF': sm_data[model]}
        
        # Precipitation
        pr_changes = get_seasonal_precipitation_change(model)
        if pr_changes and 'DJF' in pr_changes:
            row['PR_DJF'] = pr_changes['DJF']
        
        # Evaporation
        evap_changes = get_seasonal_evaporation_change(model)
        if evap_changes and 'DJF' in evap_changes:
            row['EVAP_DJF'] = evap_changes['DJF']
        
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    # Calculate P - E
    df['P_E_DJF'] = df['PR_DJF'] - df['EVAP_DJF']
    
    # Filter to models with complete data
    combo_data = df[['model', 'P_E_DJF', 'SM_DJF']].dropna()
    
    print(f"Models with complete data: {len(combo_data)}")
    
    if len(combo_data) < 2:
        print("ERROR: Insufficient data for plotting")
        return
    
    # Calculate correlation
    x_vals = combo_data['P_E_DJF'].values
    y_vals = combo_data['SM_DJF'].values
    
    slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
    
    # Spearman correlation
    r_spearman, p_spearman = stats.spearmanr(x_vals, y_vals)
    
    print(f"\nCorrelation Statistics:")
    print(f"  Pearson:  R={r_val:.4f}, p={p_val:.4f}")
    print(f"  Spearman: R={r_spearman:.4f}, p={p_spearman:.4f}")
    print(f"  Sample size: n={len(combo_data)}")
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=100, zorder=3)
    
    # Add model labels
    for idx, row in combo_data.iterrows():
        ax.annotate(row['model'], 
                   (row['P_E_DJF'], row['SM_DJF']),
                   fontsize=8, alpha=0.6, 
                   xytext=(5, 5), textcoords='offset points',
                   ha='left')
    
    # Regression line
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, 'r--', linewidth=2, label=f'Linear fit (R={r_val:.3f})', zorder=2)
    
    # Labels and title
    ax.set_xlabel('DJF P - E Change (mm/day)', fontsize=12, fontweight='bold')
    ax.set_ylabel('DJF Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax.set_title('DJF P-E Change vs Soil Moisture Change\n' + 
                 f'Pearson R={r_val:.3f} (p={p_val:.4f}), Spearman R={r_spearman:.3f} (p={p_spearman:.4f}), n={len(combo_data)}',
                 fontsize=13, fontweight='bold', pad=15)
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--', zorder=1)
    
    # Add reference lines
    ax.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axvline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    # Add text box with statistics
    textstr = f'Pearson: R={r_val:.3f}, p={p_val:.4f}\n'
    textstr += f'Spearman: R={r_spearman:.3f}, p={p_spearman:.4f}\n'
    textstr += f'n={len(combo_data)} models\n'
    textstr += f'Slope: {slope:.2f} %/(mm/day)'
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    # Legend
    ax.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    
    # Save
    outfile = os.path.join(OUTPUT_DIR, 'djf_p_e_change_vs_sm.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved plot to: {outfile}")
    
    # Also create a version without labels for cleaner look
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    
    ax2.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=100, zorder=3)
    ax2.plot(x_line, y_line, 'r--', linewidth=2, label=f'Linear fit (R={r_val:.3f})', zorder=2)
    
    ax2.set_xlabel('DJF P - E Change (mm/day)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('DJF Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax2.set_title('DJF P-E Change vs Soil Moisture Change\n' + 
                  f'Most Robust Driver for Winter SM (R={r_val:.3f}, p={p_val:.4f})',
                  fontsize=13, fontweight='bold', pad=15)
    
    ax2.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax2.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax2.axvline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    ax2.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    
    outfile2 = os.path.join(OUTPUT_DIR, 'djf_p_e_change_vs_sm_clean.png')
    plt.savefig(outfile2, dpi=300, bbox_inches='tight')
    print(f"✓ Saved clean plot to: {outfile2}")
    
    print("\n=== Plotting Complete ===")

if __name__ == '__main__':
    main()










