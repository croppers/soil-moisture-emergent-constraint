#!/usr/bin/env python3
"""
Simplified script to generate Figure S2: Combined d01 climatology + scatter comparison
Based on the original plot_figure_s4_combined.py
"""

import os
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats
import seaborn as sns

# Import our custom utility functions
from compute_metrics_utils import compute_all_regional_metrics

# Configuration
DATA_DIR = 'data'
OUTPUT_DIR = 'output/figures_supplemental'

NON_BC_TS_FILE = f'{DATA_DIR}/timeseries_data/wus_d3/regional_timeseries_d01_historical.nc'
BC_TS_FILE = f'{DATA_DIR}/timeseries_data/wus_d3_bc/regional_timeseries_d01_historical_bc.nc'
BC_METRICS_FILE = f'{DATA_DIR}/timeseries_data/regional_metrics_wus_d3_bc.csv'

VAR_NAME = 'regional_mean_sm'
NON_BC_ENSEMBLE_KEY = 'wus_d01'
BC_ENSEMBLE_KEY = 'wus_d3_bc'

MONTH_NAMES = [pd.Timestamp(f'2000-{m}-01').strftime('%b') for m in range(1, 13)]

# Font sizes
TITLE_FONTSIZE = 12
LABEL_FONTSIZE = 10
TICK_LABEL_FONTSIZE = 9
LEGEND_FONTSIZE = 9
PANEL_LETTER_FONTSIZE = 12
ANNOTATION_FONTSIZE = 8

# Colors
COLOR_NON_BC = 'tab:blue'
COLOR_BC = 'tab:orange'

def calculate_climatology_stats(filepath, var_name):
    """Loads data, calculates mean climatology, std dev, and amplitudes."""
    try:
        ds = xr.open_dataset(filepath, engine='h5netcdf')
        da = ds[var_name]
        
        model_clims = []
        amplitudes = []

        if 'model' not in da.dims:
             print(f"Warning: No 'model' dimension found in {filepath}.")
             if da.time.size > 0:
                clim = da.groupby('time.month').mean(dim='time', skipna=True)
                if clim.month.size == 12 and clim.notnull().any():
                    model_clims.append(clim)
                    amp = clim.max(skipna=True) - clim.min(skipna=True)
                    if not np.isnan(amp.item()):
                        amplitudes.append(amp.item())
        else:
            # Process each model
            for model_id in da['model'].values:
                model_ts = da.sel(model=model_id)
                if model_ts.time.size > 0:
                    model_clim = model_ts.groupby('time.month').mean(dim='time', skipna=True)
                    if model_clim.month.size == 12 and model_clim.notnull().any():
                        model_clims.append(model_clim)
                        amp = model_clim.max(skipna=True) - model_clim.min(skipna=True)
                        if not np.isnan(amp.item()):
                            amplitudes.append(amp.item())

        # Calculate ensemble mean and std dev from individual model climatologies
        if model_clims:
            aligned_clims = [mc.rename({'month':'month'}) for mc in model_clims if 'month' in mc.coords]
            if aligned_clims:
                stacked_clims = xr.concat(aligned_clims, dim='model_idx')
                ensemble_mean_clim = stacked_clims.mean(dim='model_idx', skipna=True)
                ensemble_std_clim = stacked_clims.std(dim='model_idx', skipna=True)
            else:
                ensemble_mean_clim = None
                ensemble_std_clim = None
        else:
            ensemble_mean_clim = None
            ensemble_std_clim = None
            
        ds.close()
        return ensemble_mean_clim, ensemble_std_clim, amplitudes
        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None, None, []

def plot_climatology_panel(ax, clim_non_bc, std_non_bc, clim_bc, std_bc):
    """Plot the climatology comparison panel."""
    # Plot Non-BC climatology
    if clim_non_bc is not None:
        ax.plot(clim_non_bc['month'], clim_non_bc, color=COLOR_NON_BC, linewidth=2, label='Non-BC', zorder=5)
        if std_non_bc is not None:
             ax.fill_between(clim_non_bc['month'].data, (clim_non_bc - std_non_bc).data, (clim_non_bc + std_non_bc).data,
                              color=COLOR_NON_BC, alpha=0.2, zorder=1)
    else:
        ax.text(0.5, 0.6, 'Non-BC Data\nNot Available', ha='center', va='center', transform=ax.transAxes, color=COLOR_NON_BC)

    # Plot BC climatology
    if clim_bc is not None:
        ax.plot(clim_bc['month'], clim_bc, color=COLOR_BC, linewidth=2, label='BC', zorder=6)
        if std_bc is not None:
             ax.fill_between(clim_bc['month'].data, (clim_bc - std_bc).data, (clim_bc + std_bc).data,
                              color=COLOR_BC, alpha=0.2, zorder=2)
    else:
        ax.text(0.5, 0.4, 'BC Data\nNot Available', ha='center', va='center', transform=ax.transAxes, color=COLOR_BC)

    ax.set_ylabel('Soil Moisture (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    ax.set_xticks(ticks=np.arange(1, 13))
    ax.set_xticklabels(MONTH_NAMES, fontsize=TICK_LABEL_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_LABEL_FONTSIZE)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_boxplot_panel(ax, amps_non_bc, amps_bc):
    """Plot the amplitude boxplot panel."""
    boxplot_data = []
    boxplot_labels = []
    boxplot_colors = []
    
    if amps_non_bc:
        boxplot_data.append(amps_non_bc)
        boxplot_labels.append('Non-BC')
        boxplot_colors.append(COLOR_NON_BC)
    if amps_bc:
        boxplot_data.append(amps_bc)
        boxplot_labels.append('BC')
        boxplot_colors.append(COLOR_BC)

    if boxplot_data:
        bp = ax.boxplot(boxplot_data, tick_labels=boxplot_labels, patch_artist=True, widths=0.6,
                        medianprops=dict(color='black', linewidth=1.5))
        for patch, color in zip(bp['boxes'], boxplot_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    else:
        ax.text(0.5, 0.5, 'Amplitude Data\nNot Available', ha='center', va='center', transform=ax.transAxes)
        
    ax.set_ylabel('Soil Moisture Amplitude (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis='x', labelsize=TICK_LABEL_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_LABEL_FONTSIZE)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_combined_scatter_panel(ax, df_non_bc, df_bc):
    """Plot the combined scatter panel with both Non-BC and BC data."""
    # Plot Non-BC data
    if df_non_bc is not None and not df_non_bc.empty:
        df_non_bc_clean = df_non_bc[['hist_amplitude', 'pct_change']].dropna()
        if not df_non_bc_clean.empty and len(df_non_bc_clean) >= 2:
            # Scatter plot
            ax.scatter(df_non_bc_clean['hist_amplitude'], df_non_bc_clean['pct_change'], 
                      color=COLOR_NON_BC, alpha=0.7, s=50, label='Non-BC', zorder=3)
            
            # Regression line
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                df_non_bc_clean['hist_amplitude'], df_non_bc_clean['pct_change'])
            x_range = np.array([df_non_bc_clean['hist_amplitude'].min(), df_non_bc_clean['hist_amplitude'].max()])
            y_pred = intercept + slope * x_range
            ax.plot(x_range, y_pred, color=COLOR_NON_BC, linewidth=2, linestyle='--', zorder=2)
            
            # Add R and p-value annotation for Non-BC
            ax.text(0.05, 0.15, f'Non-BC: R = {r_value:.2f}, p = {p_value:.2f}', 
                   transform=ax.transAxes, ha='left', va='bottom', fontsize=ANNOTATION_FONTSIZE)

    # Plot BC data
    if df_bc is not None and not df_bc.empty:
        df_bc_clean = df_bc[['hist_amplitude', 'pct_change']].dropna()
        if not df_bc_clean.empty and len(df_bc_clean) >= 2:
            # Scatter plot
            ax.scatter(df_bc_clean['hist_amplitude'], df_bc_clean['pct_change'], 
                      color=COLOR_BC, alpha=0.7, s=50, label='BC', zorder=3)
            
            # Regression line
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                df_bc_clean['hist_amplitude'], df_bc_clean['pct_change'])
            x_range = np.array([df_bc_clean['hist_amplitude'].min(), df_bc_clean['hist_amplitude'].max()])
            y_pred = intercept + slope * x_range
            ax.plot(x_range, y_pred, color=COLOR_BC, linewidth=2, linestyle='--', zorder=2)
            
            # Add R and p-value annotation for BC
            ax.text(0.05, 0.05, f'BC: R = {r_value:.2f}, p = {p_value:.2f}', 
                   transform=ax.transAxes, ha='left', va='bottom', fontsize=ANNOTATION_FONTSIZE)

    ax.set_xlabel('Historical Seasonal Amplitude (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    ax.set_ylabel('Soil Moisture % Change', fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis='both', labelsize=TICK_LABEL_FONTSIZE)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Set lower x-axis bound to 2 as requested
    ax.set_xlim(left=2)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Generating Figure S4...")
    
    # Load climatology data
    print("=== Loading climatology data ===")
    clim_non_bc, std_non_bc, amps_non_bc = calculate_climatology_stats(NON_BC_TS_FILE, VAR_NAME)
    clim_bc, std_bc, amps_bc = calculate_climatology_stats(BC_TS_FILE, VAR_NAME)
    
    # Load scatter plot data
    print("=== Loading scatter plot data ===")
    # Compute non-BC metrics from first principles
    print("  Computing soil moisture metrics from first principles...")
    df_all_metrics = compute_all_regional_metrics(DATA_DIR)
    df_non_bc = df_all_metrics[df_all_metrics['ensemble'] == NON_BC_ENSEMBLE_KEY].copy()
    if df_non_bc.empty:
        print(f"Warning: No data found for ensemble '{NON_BC_ENSEMBLE_KEY}'")
        df_non_bc = None

    # Load BC metrics from CSV (these are not computed by our utility)
    try:
        df_bc = pd.read_csv(BC_METRICS_FILE)
        if df_bc.empty:
            print(f"Warning: No data found in {BC_METRICS_FILE}")
            df_bc = None
    except Exception as e:
        print(f"Error loading BC metrics from {BC_METRICS_FILE}: {e}")
        df_bc = None
    
    # Create figure with 3 panels: climatology, boxplot, combined scatter - reduced whitespace
    fig = plt.figure(figsize=(9, 5.5))  # Reduced from (10, 6)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], width_ratios=[3, 1],
                          hspace=0.12, wspace=0.18,  # Increased wspace from 0.12 to 0.18
                          left=0.08, right=0.92, top=0.92, bottom=0.08)  # Added explicit margins
    
    # Top row: climatology and boxplot
    ax_clim = fig.add_subplot(gs[0, 0])
    ax_box = fig.add_subplot(gs[0, 1])
    
    # Bottom row: combined scatter (spans both columns but with padding)
    # Create a new GridSpec for the bottom row to allow for padding
    gs_bottom = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], 
                                                width_ratios=[0.15, 0.7, 0.15])  # Reduced padding, increased center width
    ax_scatter = fig.add_subplot(gs_bottom[0, 1])  # Use middle column for scatter plot
    
    # Add panel labels - moved slightly
    ax_clim.text(0.02, 0.95, '(a)', transform=ax_clim.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                 fontweight='bold', va='top', ha='left', zorder=10,
                 bbox=dict(facecolor='white', edgecolor='none', pad=1))  # Reduced pad
    ax_box.text(0.02, 0.95, '(b)', transform=ax_box.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                fontweight='bold', va='top', ha='left', zorder=10,
                bbox=dict(facecolor='white', edgecolor='none', pad=1))  # Reduced pad
    ax_scatter.text(0.02, 0.95, '(c)', transform=ax_scatter.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                    fontweight='bold', va='top', ha='left', zorder=10,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1))  # Reduced pad
    
    # Plot panels
    print("=== Plotting climatology panel ===")
    plot_climatology_panel(ax_clim, clim_non_bc, std_non_bc, clim_bc, std_bc)
    
    print("=== Plotting boxplot panel ===")
    plot_boxplot_panel(ax_box, amps_non_bc, amps_bc)
    
    print("=== Plotting combined scatter panel ===")
    plot_combined_scatter_panel(ax_scatter, df_non_bc, df_bc)
    
    # Create a centralized legend showing all visual elements for BC vs Non-BC
    legend_elements = [
        Line2D([0], [0], color=COLOR_NON_BC, linewidth=2, 
               marker='o', markerfacecolor=COLOR_NON_BC, markersize=8, alpha=0.7,
               label='Non-BC'),
        Line2D([0], [0], color=COLOR_BC, linewidth=2,
               marker='o', markerfacecolor=COLOR_BC, markersize=8, alpha=0.7,
               label='BC')
    ]
    
    # Position legend horizontally centered at top of figure (inside bounds)
    fig.legend(handles=legend_elements,
               loc='upper center',
               bbox_to_anchor=(0.5, 0.98),  # Moved up from 0.94
               ncol=2,
               fontsize=LEGEND_FONTSIZE,
               frameon=False)

    # Save figure with tight bbox and minimal padding
    output_path = os.path.join(OUTPUT_DIR, 'figure_s2.png')
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"Error saving Figure S2: {e}")
    
    plt.close(fig)

if __name__ == '__main__':
    main() 