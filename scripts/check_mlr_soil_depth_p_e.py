#!/usr/bin/env python3
"""
Multiple Linear Regression: Soil Depth + P-E vs SM Change
Compare combined model to individual predictors.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import xarray as xr
import warnings
warnings.filterwarnings('ignore')

# Import existing functions
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change

# Configuration
OUTPUT_DIR = 'output/figures'

# Soil layer depth data
SOIL_DEPTH_DATA = {
    'ACCESS-CM2': 0.022,
    'BCC-CSM2-MR': 0.0175,
    'CANESM5': 0.1,
    'CESM2': 0.02,
    'CMCC-CM2-SR5': 0.021,
    'CMCC-ESM2': 0.021,
    'CNRM-CM6-1': 0.01,
    'CNRM-ESM2-1': 0.01,
    'EC-EARTH3': 0.07,
    'EC-EARTH3-VEG': 0.07,
    'FGOALS-G3': 0.0175,
    'GFDL-ESM4': 0.02,
    'IPSL-CM6A-LR': 0.008,
    'MIROC6': 0.05,
    'MPI-ESM1-2-HR': 0.06,
    'MPI-ESM1-2-LR': 0.06,
    'MRI-ESM2-0': 0.02,
    'NORESM2-LM': 0.02,
    'NORESM2-MM': 0.02,
    'TAIESM1': 0.0175,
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

def calculate_partial_correlation(x1, x2, y):
    """Calculate partial correlation of x1 with y, controlling for x2."""
    # Residuals of x1 regressed on x2
    slope_x1x2, intercept_x1x2, _, _, _ = stats.linregress(x2, x1)
    residuals_x1 = x1 - (slope_x1x2 * x2 + intercept_x1x2)
    
    # Residuals of y regressed on x2
    slope_yx2, intercept_yx2, _, _, _ = stats.linregress(x2, y)
    residuals_y = y - (slope_yx2 * x2 + intercept_yx2)
    
    # Correlation between residuals
    r_partial, p_partial = stats.pearsonr(residuals_x1, residuals_y)
    return r_partial, p_partial

def main():
    print("=== Multiple Linear Regression: Soil Depth + P-E vs SM Change ===\n")
    
    # Get SM change data
    sm_data = get_sm_change_data()
    
    # Collect data
    plot_data = []
    
    for model_name, soil_depth in SOIL_DEPTH_DATA.items():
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
    
    # Prepare data - include model column for labeling
    combo_data = df[['model', 'soil_depth', 'P_E_Annual', 'SM_Annual']].dropna()
    
    if len(combo_data) < 3:
        print("ERROR: Insufficient data")
        return
    
    X_soil = combo_data['soil_depth'].values.reshape(-1, 1)
    X_p_e = combo_data['P_E_Annual'].values.reshape(-1, 1)
    X_combined = combo_data[['soil_depth', 'P_E_Annual']].values
    y = combo_data['SM_Annual'].values
    
    print("=== Individual Predictor Models ===\n")
    
    # Model 1: Soil Depth only
    model_soil = LinearRegression()
    model_soil.fit(X_soil, y)
    y_pred_soil = model_soil.predict(X_soil)
    r2_soil = r2_score(y, y_pred_soil)
    r_soil, p_soil = stats.pearsonr(combo_data['soil_depth'].values, y)
    
    print(f"Model 1: SM ~ Soil Depth")
    print(f"  R² = {r2_soil:.4f}")
    print(f"  R = {r_soil:.4f}, p = {p_soil:.4f}")
    print(f"  Coefficient: {model_soil.coef_[0]:.4f} % per meter")
    print(f"  Intercept: {model_soil.intercept_:.4f} %")
    print()
    
    # Model 2: P-E only
    model_p_e = LinearRegression()
    model_p_e.fit(X_p_e, y)
    y_pred_p_e = model_p_e.predict(X_p_e)
    r2_p_e = r2_score(y, y_pred_p_e)
    r_p_e, p_p_e = stats.pearsonr(combo_data['P_E_Annual'].values, y)
    
    print(f"Model 2: SM ~ P-E")
    print(f"  R² = {r2_p_e:.4f}")
    print(f"  R = {r_p_e:.4f}, p = {p_p_e:.4f}")
    print(f"  Coefficient: {model_p_e.coef_[0]:.4f} % per mm/day")
    print(f"  Intercept: {model_p_e.intercept_:.4f} %")
    print()
    
    print("=== Combined Model (MLR) ===\n")
    
    # Model 3: Combined (Soil Depth + P-E)
    model_combined = LinearRegression()
    model_combined.fit(X_combined, y)
    y_pred_combined = model_combined.predict(X_combined)
    r2_combined = r2_score(y, y_pred_combined)
    
    print(f"Model 3: SM ~ Soil Depth + P-E")
    print(f"  R² = {r2_combined:.4f}")
    print(f"  Adjusted R² = {1 - (1 - r2_combined) * (len(y) - 1) / (len(y) - 2 - 1):.4f}")
    print(f"  Soil Depth coefficient: {model_combined.coef_[0]:.4f} % per meter")
    print(f"  P-E coefficient: {model_combined.coef_[1]:.4f} % per mm/day")
    print(f"  Intercept: {model_combined.intercept_:.4f} %")
    print()
    
    # Calculate F-statistic for model comparison
    # F = ((R²_full - R²_reduced) / (p_full - p_reduced)) / ((1 - R²_full) / (n - p_full - 1))
    # Compare combined vs best single predictor
    best_single_r2 = max(r2_soil, r2_p_e)
    n = len(y)
    p_full = 2  # 2 predictors
    p_reduced = 1  # 1 predictor
    
    F_stat = ((r2_combined - best_single_r2) / (p_full - p_reduced)) / ((1 - r2_combined) / (n - p_full - 1))
    F_p_value = 1 - stats.f.cdf(F_stat, p_full - p_reduced, n - p_full - 1)
    
    print(f"Model Comparison:")
    print(f"  Improvement in R²: {r2_combined - best_single_r2:.4f}")
    print(f"  F-statistic: {F_stat:.4f}")
    print(f"  p-value (F-test): {F_p_value:.4f}")
    if F_p_value < 0.05:
        print(f"  → Combined model is significantly better (p < 0.05)")
    else:
        print(f"  → Combined model is NOT significantly better (p >= 0.05)")
    print()
    
    # Partial correlations
    print("=== Partial Correlations ===\n")
    
    # Partial correlation: Soil Depth with SM, controlling for P-E
    r_partial_soil, p_partial_soil = calculate_partial_correlation(
        combo_data['soil_depth'].values,
        combo_data['P_E_Annual'].values,
        y
    )
    print(f"Soil Depth | P-E (partial correlation with SM):")
    print(f"  R = {r_partial_soil:.4f}, p = {p_partial_soil:.4f}")
    if p_partial_soil < 0.05:
        print(f"  → Soil Depth remains significant after controlling for P-E")
    else:
        print(f"  → Soil Depth NOT significant after controlling for P-E")
    print()
    
    # Partial correlation: P-E with SM, controlling for Soil Depth
    r_partial_p_e, p_partial_p_e = calculate_partial_correlation(
        combo_data['P_E_Annual'].values,
        combo_data['soil_depth'].values,
        y
    )
    print(f"P-E | Soil Depth (partial correlation with SM):")
    print(f"  R = {r_partial_p_e:.4f}, p = {p_partial_p_e:.4f}")
    if p_partial_p_e < 0.05:
        print(f"  → P-E remains significant after controlling for Soil Depth")
    else:
        print(f"  → P-E NOT significant after controlling for Soil Depth")
    print()
    
    # Create visualization
    print("=== Creating Visualization ===\n")
    
    fig = plt.figure(figsize=(18, 6))
    
    # Panel 1: Individual predictors vs SM - Soil Depth
    ax1 = plt.subplot(1, 3, 1)
    x_soil = combo_data['soil_depth'].values
    ax1.scatter(x_soil, y, alpha=0.7, edgecolor='black', s=100, zorder=3)
    
    # Add model labels
    for idx, row in combo_data.iterrows():
        ax1.annotate(row['model'], 
                    (row['soil_depth'], row['SM_Annual']),
                    fontsize=7, alpha=0.7, 
                    xytext=(3, 3), textcoords='offset points',
                    ha='left', zorder=4)
    
    x_line_soil = np.linspace(x_soil.min(), x_soil.max(), 100)
    y_line_soil = model_soil.predict(x_line_soil.reshape(-1, 1))
    sig_str = "***" if p_soil < 0.001 else "**" if p_soil < 0.01 else "*" if p_soil < 0.05 else "ns"
    ax1.plot(x_line_soil, y_line_soil, 'r--', linewidth=2, zorder=2, label=f'R²={r2_soil:.3f} ({sig_str})')
    ax1.set_xlabel('Top Soil Layer Depth (m)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax1.set_title(f'a) SM ~ Soil Depth\nR²={r2_soil:.3f}, p={p_soil:.4f}', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, zorder=1)
    ax1.axhline(0, color='gray', linestyle='-', linewidth=0.5, zorder=1)
    ax1.legend(fontsize=10, loc='best')
    
    # Panel 2: Individual predictors vs SM - P-E
    ax2 = plt.subplot(1, 3, 2)
    x_p_e = combo_data['P_E_Annual'].values
    ax2.scatter(x_p_e, y, alpha=0.7, edgecolor='black', s=100, zorder=3)
    
    # Add model labels
    for idx, row in combo_data.iterrows():
        ax2.annotate(row['model'], 
                    (row['P_E_Annual'], row['SM_Annual']),
                    fontsize=7, alpha=0.7, 
                    xytext=(3, 3), textcoords='offset points',
                    ha='left', zorder=4)
    
    x_line_p_e = np.linspace(x_p_e.min(), x_p_e.max(), 100)
    y_line_p_e = model_p_e.predict(x_line_p_e.reshape(-1, 1))
    sig_str = "***" if p_p_e < 0.001 else "**" if p_p_e < 0.01 else "*" if p_p_e < 0.05 else "ns"
    ax2.plot(x_line_p_e, y_line_p_e, 'r--', linewidth=2, zorder=2, label=f'R²={r2_p_e:.3f} ({sig_str})')
    ax2.set_xlabel('P-E Change (mm/day)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'b) SM ~ P-E\nR²={r2_p_e:.3f}, p={p_p_e:.4f}', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, zorder=1)
    ax2.axhline(0, color='gray', linestyle='-', linewidth=0.5, zorder=1)
    ax2.axvline(0, color='gray', linestyle='-', linewidth=0.5, zorder=1)
    ax2.legend(fontsize=10, loc='best')
    
    # Panel 3: Predicted vs Observed for combined model
    ax3 = plt.subplot(1, 3, 3)
    ax3.scatter(y, y_pred_combined, alpha=0.7, edgecolor='black', s=100, zorder=3)
    
    # Add model labels
    for i, (idx, row) in enumerate(combo_data.iterrows()):
        ax3.annotate(row['model'], 
                    (row['SM_Annual'], y_pred_combined[i]),
                    fontsize=7, alpha=0.7, 
                    xytext=(3, 3), textcoords='offset points',
                    ha='left', zorder=4)
    
    # Add 1:1 line
    min_val = min(y.min(), y_pred_combined.min())
    max_val = max(y.max(), y_pred_combined.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, zorder=2, label='1:1 line')
    ax3.set_xlabel('Observed SM Change (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Predicted SM Change (%)', fontsize=12, fontweight='bold')
    sig_str = "***" if F_p_value < 0.001 else "**" if F_p_value < 0.01 else "*" if F_p_value < 0.05 else "ns"
    ax3.set_title(f'c) Combined Model: Predicted vs Observed\nR²={r2_combined:.3f} ({sig_str})', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3, zorder=1)
    ax3.axhline(0, color='gray', linestyle='-', linewidth=0.5, zorder=1)
    ax3.axvline(0, color='gray', linestyle='-', linewidth=0.5, zorder=1)
    ax3.legend(fontsize=10, loc='best')
    
    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'mlr_soil_depth_p_e_vs_sm.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"Saved figure to {outfile}")
    
    # Summary table
    print("\n=== Model Comparison Summary ===\n")
    summary_data = [
        {
            'Model': 'Soil Depth only',
            'R²': r2_soil,
            'R': r_soil,
            'p': p_soil,
            'Coefficient': f"{model_soil.coef_[0]:.4f} %/m"
        },
        {
            'Model': 'P-E only',
            'R²': r2_p_e,
            'R': r_p_e,
            'p': p_p_e,
            'Coefficient': f"{model_p_e.coef_[0]:.4f} %/(mm/day)"
        },
        {
            'Model': 'Soil Depth + P-E',
            'R²': r2_combined,
            'R': np.sqrt(r2_combined),
            'p': F_p_value,
            'Coefficient': f"{model_combined.coef_[0]:.4f} %/m, {model_combined.coef_[1]:.4f} %/(mm/day)"
        }
    ]
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()

