#!/usr/bin/env python3
"""
Check if soil layer depth correlates with evaporation change, P-E change, or SM change.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import xarray as xr
import warnings
warnings.filterwarnings('ignore')

# Import existing functions
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change

# Configuration
OUTPUT_DIR = 'output/figures'

# Soil layer depth data from the table
SOIL_DEPTH_DATA = {
    'ACCESS-CM2': 0.022,
    'BCC-CSM2-MR': 0.0175,
    'CANESM5': 0.1,
    'CANESM5-1': 0.1,  # Note: This might not be in our dataset
    'CESM2': 0.02,
    'CMCC-CM2-SR5': 0.021,
    'CMCC-ESM2': 0.021,
    'CNRM-CM6-1': 0.01,
    'CNRM-ESM2-1': 0.01,
    'EC-EARTH3': 0.07,
    'EC-EARTH3-VEG': 0.07,
    'FGOALS-G3': 0.0175,
    'GFDL-ESM4': 0.02,
    'GISS-E2-1-G': None,  # Missing data
    'IPSL-CM6A-LR': 0.008,
    'KACE-1-0-G': 0.1,
    'MIROC6': 0.05,
    'MPI-ESM1-2-HR': 0.06,
    'MPI-ESM1-2-LR': 0.06,
    'MRI-ESM2-0': 0.02,
    'NORESM2-LM': 0.02,
    'NORESM2-MM': 0.02,
    'TAIESM1': 0.0175,
    'UKESM1-0-LL': 0.1,
}

def get_sm_change_data():
    """Get annual SM change data."""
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
                                h_annual = float(h_data.mean().item())
                                f_annual = float(f_data.mean().item())
                                if h_annual != 0:
                                    sm_data[model_upper] = ((f_annual - h_annual) / h_annual) * 100.0
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    return sm_data

def main():
    print("=== Soil Layer Depth vs Evaporation/P-E/SM Correlation Analysis ===\n")
    
    # Get SM change data
    sm_data = get_sm_change_data()
    
    # Collect data for each model
    plot_data = []
    
    for model_name, soil_depth in SOIL_DEPTH_DATA.items():
        if soil_depth is None:
            continue
        
        # Try to get evaporation, precipitation, and SM data
        model_upper = model_name.upper()
        
        evap_changes = get_seasonal_evaporation_change(model_upper)
        pr_changes = get_seasonal_precipitation_change(model_upper)
        sm_change = sm_data.get(model_upper)
        
        if evap_changes and 'Annual' in evap_changes and pr_changes and 'Annual' in pr_changes and sm_change is not None:
            row = {
                'model': model_upper,
                'soil_depth': soil_depth,
                'EVAP_Annual': evap_changes['Annual'],
                'PR_Annual': pr_changes['Annual'],
                'SM_Annual': sm_change
            }
            row['P_E_Annual'] = row['PR_Annual'] - row['EVAP_Annual']
            plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    print(f"Found data for {len(df)} models\n")
    print("Model data:")
    print(df[['model', 'soil_depth', 'EVAP_Annual', 'P_E_Annual', 'SM_Annual']].to_string(index=False))
    print()
    
    if len(df) < 3:
        print("ERROR: Need at least 3 models for correlation analysis")
        return
    
    # Calculate correlations
    print("=== Correlation Analysis ===\n")
    
    # Soil Depth vs Evaporation
    combo_data = df[['soil_depth', 'EVAP_Annual']].dropna()
    if len(combo_data) >= 3:
        x_vals = combo_data['soil_depth'].values
        y_vals = combo_data['EVAP_Annual'].values
        r_val, p_val = stats.pearsonr(x_vals, y_vals)
        slope, intercept, _, _, _ = stats.linregress(x_vals, y_vals)
        print(f"Soil Depth vs Evaporation Change:")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        print(f"  Slope: {slope:.4f} mm/day per meter")
        if p_val < 0.05:
            print(f"  → Statistically significant (p < 0.05)")
        else:
            print(f"  → NOT statistically significant (p >= 0.05)")
        print()
    else:
        print("Soil Depth vs Evaporation: Insufficient data\n")
    
    # Soil Depth vs P-E
    combo_data = df[['soil_depth', 'P_E_Annual']].dropna()
    if len(combo_data) >= 3:
        x_vals = combo_data['soil_depth'].values
        y_vals = combo_data['P_E_Annual'].values
        r_val, p_val = stats.pearsonr(x_vals, y_vals)
        slope, intercept, _, _, _ = stats.linregress(x_vals, y_vals)
        print(f"Soil Depth vs P-E Change:")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        print(f"  Slope: {slope:.4f} mm/day per meter")
        if p_val < 0.05:
            print(f"  → Statistically significant (p < 0.05)")
        else:
            print(f"  → NOT statistically significant (p >= 0.05)")
        print()
    else:
        print("Soil Depth vs P-E: Insufficient data\n")
    
    # Soil Depth vs SM Change
    combo_data = df[['soil_depth', 'SM_Annual']].dropna()
    if len(combo_data) >= 3:
        x_vals = combo_data['soil_depth'].values
        y_vals = combo_data['SM_Annual'].values
        r_val, p_val = stats.pearsonr(x_vals, y_vals)
        slope, intercept, _, _, _ = stats.linregress(x_vals, y_vals)
        print(f"Soil Depth vs SM Change:")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        print(f"  Slope: {slope:.4f} % per meter")
        if p_val < 0.05:
            print(f"  → Statistically significant (p < 0.05)")
        else:
            print(f"  → NOT statistically significant (p >= 0.05)")
        print()
    else:
        print("Soil Depth vs SM: Insufficient data\n")
    
    # Also check Spearman correlation (non-parametric)
    print("=== Spearman (Rank) Correlation ===\n")
    
    combo_data = df[['soil_depth', 'EVAP_Annual']].dropna()
    if len(combo_data) >= 3:
        r_val, p_val = stats.spearmanr(combo_data['soil_depth'].values, combo_data['EVAP_Annual'].values)
        print(f"Soil Depth vs Evaporation Change (Spearman):")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        print()
    
    combo_data = df[['soil_depth', 'P_E_Annual']].dropna()
    if len(combo_data) >= 3:
        r_val, p_val = stats.spearmanr(combo_data['soil_depth'].values, combo_data['P_E_Annual'].values)
        print(f"Soil Depth vs P-E Change (Spearman):")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        print()
    
    combo_data = df[['soil_depth', 'SM_Annual']].dropna()
    if len(combo_data) >= 3:
        r_val, p_val = stats.spearmanr(combo_data['soil_depth'].values, combo_data['SM_Annual'].values)
        print(f"Soil Depth vs SM Change (Spearman):")
        print(f"  R = {r_val:.4f}, p = {p_val:.4f}, n = {len(combo_data)}")
        print()
    
    # Create visualization
    print("=== Creating Visualization ===\n")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Panel 1: Soil Depth vs Evaporation
    ax = axes[0]
    combo_data = df[['soil_depth', 'EVAP_Annual', 'model']].dropna()
    if len(combo_data) >= 3:
        x_vals = combo_data['soil_depth'].values
        y_vals = combo_data['EVAP_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=80)
        
        # Add model labels
        for idx, row in combo_data.iterrows():
            ax.annotate(row['model'], 
                       (row['soil_depth'], row['EVAP_Annual']),
                       fontsize=7, alpha=0.7,
                       xytext=(3, 3), textcoords='offset points',
                       ha='left')
        
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Soil Depth vs Evaporation Change\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Top Soil Layer Depth (m)', fontsize=11)
        ax.set_ylabel('Evaporation Change (mm/day)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Panel 2: Soil Depth vs P-E
    ax = axes[1]
    combo_data = df[['soil_depth', 'P_E_Annual', 'model']].dropna()
    if len(combo_data) >= 3:
        x_vals = combo_data['soil_depth'].values
        y_vals = combo_data['P_E_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=80)
        
        # Add model labels
        for idx, row in combo_data.iterrows():
            ax.annotate(row['model'], 
                       (row['soil_depth'], row['P_E_Annual']),
                       fontsize=7, alpha=0.7,
                       xytext=(3, 3), textcoords='offset points',
                       ha='left')
        
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Soil Depth vs P-E Change\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Top Soil Layer Depth (m)', fontsize=11)
        ax.set_ylabel('P-E Change (mm/day)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    
    # Panel 3: Soil Depth vs SM
    ax = axes[2]
    combo_data = df[['soil_depth', 'SM_Annual', 'model']].dropna()
    if len(combo_data) >= 3:
        x_vals = combo_data['soil_depth'].values
        y_vals = combo_data['SM_Annual'].values
        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
        
        ax.scatter(x_vals, y_vals, alpha=0.7, edgecolor='black', s=80)
        
        # Add model labels
        for idx, row in combo_data.iterrows():
            ax.annotate(row['model'], 
                       (row['soil_depth'], row['SM_Annual']),
                       fontsize=7, alpha=0.7,
                       xytext=(3, 3), textcoords='offset points',
                       ha='left')
        
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=2)
        sig_str = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax.set_title(f'Soil Depth vs SM Change\nR={r_val:.3f} ({sig_str}), p={p_val:.4f}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Top Soil Layer Depth (m)', fontsize=11)
        ax.set_ylabel('Soil Moisture Change (%)', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'soil_depth_vs_evap_p_e_sm.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"Saved figure to {outfile}")
    
    # Summary table
    print("\n=== Summary Table ===\n")
    summary_data = []
    
    # Evap correlation
    combo_data = df[['soil_depth', 'EVAP_Annual']].dropna()
    if len(combo_data) >= 3:
        r_pearson, p_pearson = stats.pearsonr(combo_data['soil_depth'].values, combo_data['EVAP_Annual'].values)
        r_spearman, p_spearman = stats.spearmanr(combo_data['soil_depth'].values, combo_data['EVAP_Annual'].values)
        summary_data.append({
            'Variable': 'Evaporation',
            'Pearson R': r_pearson,
            'Pearson p': p_pearson,
            'Spearman R': r_spearman,
            'Spearman p': p_spearman,
            'n': len(combo_data)
        })
    
    # P-E correlation
    combo_data = df[['soil_depth', 'P_E_Annual']].dropna()
    if len(combo_data) >= 3:
        r_pearson, p_pearson = stats.pearsonr(combo_data['soil_depth'].values, combo_data['P_E_Annual'].values)
        r_spearman, p_spearman = stats.spearmanr(combo_data['soil_depth'].values, combo_data['P_E_Annual'].values)
        summary_data.append({
            'Variable': 'P-E',
            'Pearson R': r_pearson,
            'Pearson p': p_pearson,
            'Spearman R': r_spearman,
            'Spearman p': p_spearman,
            'n': len(combo_data)
        })
    
    # SM correlation
    combo_data = df[['soil_depth', 'SM_Annual']].dropna()
    if len(combo_data) >= 3:
        r_pearson, p_pearson = stats.pearsonr(combo_data['soil_depth'].values, combo_data['SM_Annual'].values)
        r_spearman, p_spearman = stats.spearmanr(combo_data['soil_depth'].values, combo_data['SM_Annual'].values)
        summary_data.append({
            'Variable': 'SM',
            'Pearson R': r_pearson,
            'Pearson p': p_pearson,
            'Spearman R': r_spearman,
            'Spearman p': p_spearman,
            'n': len(combo_data)
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()

