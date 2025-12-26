#!/usr/bin/env python3
"""
Modified Figure 4 script with letters color-coded by SSP3-7.0 precipitation trends
Uses a perceptually uniform color gradient (viridis) instead of uniform pink
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import linregress

# Import our custom utility functions
from compute_metrics_utils import compute_cmip6_metrics

# Configuration
DATA_DIR = '../data'
OUTPUT_DIR = '../output/figures'
PRECIP_TRENDS_FILE = f'{DATA_DIR}/cmip6_precipitation_trends.csv'

# Regional bounds and time periods
HIST_YEARS = (1980, 2014)
FUT_YEARS = (2070, 2099)

# Data files
OBS_FILE = f'{DATA_DIR}/obs_data/seasonal_amplitudes.csv'

# Define soil depths from the provided table (model_name: depth_in_meters)
SOIL_DEPTHS_CMIP6 = {
    "ACCESS-CM2": 0.022,
    "BCC-CSM2-MR": 0.02,
    "CanESM5": 0.1,
    "CanESM5-1": 0.1,
    "CESM2": 0.0175,
    "CMCC-CM2-SR5": 0.0175,
    "CMCC-ESM2": 0.0175,
    "CNRM-CM6-1": 0.01,
    "CNRM-ESM2-1": 0.01,
    "EC-Earth3": 0.07,
    "EC-Earth3-Veg": 0.07,
    "FGOALS-g3": 0.0175,
    "GFDL-ESM4": 0.02,
    # "GISS-E2-1-G": 0.1, # Excluded
    "IPSL-CM6A-LR": 0.00098,
    "KACE-1-0-G": 0.1,
    # "MIROC6": 0.05, # Excluded
    "MPI-ESM1-2-HR": 0.065,
    "MPI-ESM1-2-LR": 0.065,
    "MRI-ESM2-0": 0.05,
    "NorESM2-LM": 0.0175,
    "NorESM2-MM": 0.0175,
    "TaiESM1": 0.0175,
    "UKESM1-0-LL": 0.1,
}

# Convert depths to cm for plotting
SOIL_DEPTHS_CMIP6_CM = {model: depth * 100 for model, depth in SOIL_DEPTHS_CMIP6.items()}

# Colors and styling
OBS_MEAN_COLOR = 'black'
OBS_SHADE_COLOR = 'grey'

AXIS_LABEL_FONTSIZE = 15
TICK_LABEL_FONTSIZE = 12
REGRESSION_TEXT_FONTSIZE = 11
ANNOTATE_FONTSIZE = 9

def load_precipitation_trends():
    """Load precipitation trend data"""
    if not os.path.exists(PRECIP_TRENDS_FILE):
        print(f"Warning: Precipitation trends file not found at {PRECIP_TRENDS_FILE}")
        return None
    
    try:
        df = pd.read_csv(PRECIP_TRENDS_FILE)
        # Create dictionary mapping model to precipitation change
        precip_dict = dict(zip(df['model'], df['precip_change_pct']))
        print(f"Loaded precipitation trends for {len(precip_dict)} models")
        return precip_dict
    except Exception as e:
        print(f"Error loading precipitation trends: {e}")
        return None

def get_color_for_precip_change(precip_change, vmin, vmax, colormap='viridis'):
    """Get color for a given precipitation change value"""
    # Normalize value to 0-1 range
    norm_value = (precip_change - vmin) / (vmax - vmin)
    norm_value = np.clip(norm_value, 0, 1)  # Ensure within bounds
    
    # Get color from colormap
    cmap = plt.colormaps.get_cmap(colormap)
    return cmap(norm_value)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load precipitation trends
    precip_trends = load_precipitation_trends()
    if precip_trends is None:
        print("Cannot create color-coded figure without precipitation trends. Exiting.")
        return

    # Compute CMIP6 metrics directly
    computed_metrics = compute_cmip6_metrics(DATA_DIR)
    
    # --- Load observational data ---
    obs_mean_amp = None
    obs_std_amp = None
    if os.path.exists(OBS_FILE):
        try:
            obs_df = pd.read_csv(OBS_FILE)
            if 'Seasonal_Amplitude' in obs_df.columns and not obs_df['Seasonal_Amplitude'].empty:
                valid_obs_amps = obs_df['Seasonal_Amplitude'].dropna()
                if len(valid_obs_amps) > 0:
                    obs_mean_amp = valid_obs_amps.mean()
                    obs_std_amp = valid_obs_amps.std()
        except Exception as e:
            print(f"Warning: Could not load observational data: {e}")

    # --- Prepare data for plotting ---
    model_depths_for_plot = []
    model_hist_amps_for_plot = []
    model_pct_changes_for_plot = []
    model_names_for_plot = []
    model_precip_trends_for_plot = []

    for model_name in computed_metrics:
        if model_name in SOIL_DEPTHS_CMIP6:
            metrics = computed_metrics[model_name]
            if not np.isnan(metrics['hist_amplitude']) and not np.isnan(metrics['pct_change']):
                # Only include models that have precipitation trend data
                if model_name in precip_trends:
                    model_depths_for_plot.append(SOIL_DEPTHS_CMIP6_CM[model_name])
                    model_hist_amps_for_plot.append(metrics['hist_amplitude'])
                    model_pct_changes_for_plot.append(metrics['pct_change'])
                    model_names_for_plot.append(model_name)
                    model_precip_trends_for_plot.append(precip_trends[model_name])
                else:
                    print(f"Skipping {model_name}: no precipitation trend data")

    if not model_depths_for_plot:
        print("No CMIP6 model data available to plot. Exiting.")
        return

    print(f"\nFound {len(model_depths_for_plot)} CMIP6 models with complete data")

    # Calculate color scale bounds
    vmin = min(model_precip_trends_for_plot)
    vmax = max(model_precip_trends_for_plot)
    print(f"Precipitation change range: {vmin:.1f}% to {vmax:.1f}%")

    # --- Two-panel figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 9), sharex=True)
    plt.subplots_adjust(left=0.07, right=0.85, top=0.90, bottom=0.15, wspace=0.2)

    # Add panel labels
    ax1.text(0.02, 0.98, '(a)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top', ha='left', color='black')
    ax2.text(0.02, 0.98, '(b)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top', ha='left', color='black')

    # Shared letter mapping for both panels
    letters = [chr(ord('A') + i) for i in range(len(model_names_for_plot))]
    coords_hist = [(model_depths_for_plot[i], model_hist_amps_for_plot[i]) for i in range(len(letters))]
    coords_fut = [(model_depths_for_plot[i], model_pct_changes_for_plot[i]) for i in range(len(letters))]
    
    # Define merge groups for historical panel - only use letters that exist
    available_letters = set(letters)
    merge_groups = {}
    exclude = set()
    
    # Only create merge groups for letters that actually exist
    potential_groups = {
        ('I','H'):'I/H', 
        ('C','D'):'C/D', 
        ('J','K'):'J/K', 
        ('G','F'):'G/F',  # Removed U since we don't have enough models
        ('E','T'):'E/T'
    }
    
    for grp, lbl in potential_groups.items():
        if all(l in available_letters for l in grp):
            merge_groups[grp] = lbl
            exclude.update(grp)

    # Panel 1: Historical Seasonal Amplitude
    for i, letter in enumerate(letters):
        x, y = coords_hist[i]
        precip_change = model_precip_trends_for_plot[i]
        color = get_color_for_precip_change(precip_change, vmin, vmax)
        
        if letter not in exclude:
            ax1.text(x, y, letter, fontsize=ANNOTATE_FONTSIZE+2, fontweight='bold', 
                    ha='center', va='center', color=color)
    
    for grp, lbl in merge_groups.items():
        pts = [coords_hist[letters.index(l)] for l in grp]
        if len(pts)==len(grp):
            xs, ys = zip(*pts)
            # Use average precipitation change for merged groups
            precip_changes = [model_precip_trends_for_plot[letters.index(l)] for l in grp]
            avg_precip_change = np.mean(precip_changes)
            color = get_color_for_precip_change(avg_precip_change, vmin, vmax)
            ax1.text(sum(xs)/len(xs), sum(ys)/len(ys), lbl, fontsize=ANNOTATE_FONTSIZE+2, 
                    fontweight='bold', ha='center', va='center', color=color)
    
    # Obs layer
    if obs_mean_amp is not None and obs_std_amp is not None:
        ax1.axhline(obs_mean_amp, color=OBS_MEAN_COLOR, linestyle='--', linewidth=2)
        ax1.axhspan(obs_mean_amp-obs_std_amp, obs_mean_amp+obs_std_amp, color=OBS_SHADE_COLOR, alpha=0.3)
    
    # Regression text
    if len(model_depths_for_plot)>=2:
        rh = linregress(np.array(model_depths_for_plot), np.array(model_hist_amps_for_plot))
        reg_text_h = f'$R = {rh.rvalue:.2f}$\n$p = {rh.pvalue:.3f}$'
    else:
        reg_text_h = ''
    
    # Axes formatting
    ax1.set_xlabel('Top Soil Layer Depth (cm)', fontsize=AXIS_LABEL_FONTSIZE)
    ax1.set_ylabel('Historical Soil Moisture Seasonal Amplitude (kg m⁻²)', fontsize=AXIS_LABEL_FONTSIZE)
    ax1.grid(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_xlim(-0.5,12)
    
    y1 = model_hist_amps_for_plot.copy()
    if obs_mean_amp is not None and obs_std_amp is not None:
        y1+=[obs_mean_amp+obs_std_amp, obs_mean_amp-obs_std_amp]
    ymin1, ymax1 = min(y1), max(y1)
    dy1 = ymax1-ymin1
    ax1.set_ylim(ymin1-0.1*dy1, ymax1+0.1*dy1)
    
    ax1.text(0.02,0.02,reg_text_h,transform=ax1.transAxes,fontsize=REGRESSION_TEXT_FONTSIZE,va='bottom',ha='left')

    # Panel 2: Future SM Change
    # Plot grouped and individual letters on the future panel - only use letters that exist
    future_merge_groups = {}
    future_exclude = set()
    
    potential_future_groups = {
        ('A','E','G','S'): 'A/E/G/S',  # Removed T if it doesn't exist
        ('C','O'): 'C/O'
    }
    
    for grp, lbl in potential_future_groups.items():
        if all(l in available_letters for l in grp):
            future_merge_groups[grp] = lbl
            future_exclude.update(grp)
    
    for i, letter in enumerate(letters):
        x, y = coords_fut[i]
        precip_change = model_precip_trends_for_plot[i]
        color = get_color_for_precip_change(precip_change, vmin, vmax)
        
        if letter not in future_exclude:
            ax2.text(x, y, letter, fontsize=ANNOTATE_FONTSIZE+2, fontweight='bold',
                     ha='center', va='center', color=color)
    
    # Plot merged group labels at centroids
    for grp, lbl in future_merge_groups.items():
        pts = [coords_fut[letters.index(l)] for l in grp]
        if len(pts) == len(grp):
            xs, ys = zip(*pts)
            # Use average precipitation change for merged groups
            precip_changes = [model_precip_trends_for_plot[letters.index(l)] for l in grp]
            avg_precip_change = np.mean(precip_changes)
            color = get_color_for_precip_change(avg_precip_change, vmin, vmax)
            ax2.text(sum(xs)/len(xs), sum(ys)/len(ys), lbl, fontsize=ANNOTATE_FONTSIZE+2, 
                     fontweight='bold', ha='center', va='center', color=color)
    
    if len(model_depths_for_plot)>=2:
        rf = linregress(np.array(model_depths_for_plot), np.array(model_pct_changes_for_plot))
        reg_text_f = f'$R = {rf.rvalue:.2f}$\n$p = {rf.pvalue:.3f}$'
    else:
        reg_text_f = ''
    
    ax2.set_xlabel('Top Soil Layer Depth (cm)', fontsize=AXIS_LABEL_FONTSIZE)
    ax2.set_ylabel('Percentage Change in Mean Soil Moisture (kg m⁻²)', fontsize=AXIS_LABEL_FONTSIZE)
    ax2.grid(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.set_xlim(-0.5,12)
    
    y2 = model_pct_changes_for_plot.copy()
    ymin2, ymax2 = min(y2), max(y2)
    dy2 = ymax2-ymin2
    ax2.set_ylim(ymin2-0.1*dy2, ymax2+0.1*dy2)
    ax2.text(0.02,0.02,reg_text_f,transform=ax2.transAxes,fontsize=REGRESSION_TEXT_FONTSIZE,va='bottom',ha='left')

    # Model mapping with precipitation trends
    mapping_ax = fig.add_axes([0.86,0.15,0.13,0.7])
    mapping_ax.axis('off')
    
    lines = []
    for i in range(len(letters)):
        precip_change = model_precip_trends_for_plot[i]
        model_name = model_names_for_plot[i]
        lines.append(f"{letters[i]}: {model_name} ({precip_change:+.1f}%)")
    
    sp = 1.0/len(lines)
    for idx, ln in enumerate(lines):
        precip_change = model_precip_trends_for_plot[idx]
        color = get_color_for_precip_change(precip_change, vmin, vmax)
        mapping_ax.text(0,1-idx*sp,ln,transform=mapping_ax.transAxes,fontsize=9,va='top',ha='left',color=color)

    # Add colorbar
    cmap = plt.colormaps.get_cmap('viridis')
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    
    # Position colorbar below the legend
    cbar_ax = fig.add_axes([0.86, 0.05, 0.13, 0.03])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, orientation='horizontal')
    cbar.set_label('SSP3-7.0 Precipitation Change (%)', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    # Save figure
    output_file = os.path.join(OUTPUT_DIR, 'figure_4_colored.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0.1)
    print(f"Saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    main() 