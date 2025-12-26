#!/usr/bin/env python3
"""
Generate Figure 4: Soil Depth vs Historical Amplitude
Computes regional metrics directly using shared utility functions.
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Import our custom utility functions
from compute_metrics_utils import compute_cmip6_metrics

# Configuration
DATA_DIR = 'data'
OUTPUT_DIR = 'output/figures'

# Data files
OBS_FILE = f'{DATA_DIR}/obs_data/seasonal_amplitudes.csv'

# Define soil depths from the provided table (model_name: depth_in_meters)
SOIL_DEPTHS_CMIP6 = {
    "ACCESS-CM2": 0.022,
    "BCC-CSM2-MR": 0.0175,
    "CanESM5": 0.1,
    "CanESM5-1": 0.1,
    "CESM2": 0.02,
    "CMCC-CM2-SR5": 0.021,
    "CMCC-ESM2": 0.021,
    "CNRM-CM6-1": 0.01,
    "CNRM-ESM2-1": 0.01,
    "EC-Earth3": 0.07,
    "EC-Earth3-Veg": 0.07,
    "FGOALS-g3": 0.0175,
    "GFDL-ESM4": 0.02,
    "IPSL-CM6A-LR": 0.008,
    "KACE-1-0-G": 0.1,
    "MIROC6": 0.05,
    "MPI-ESM1-2-HR": 0.06,
    "MPI-ESM1-2-LR": 0.06,
    "MRI-ESM2-0": 0.02,
    "NorESM2-LM": 0.02,
    "NorESM2-MM": 0.02,
    "TaiESM1": 0.0175,
    "UKESM1-0-LL": 0.1,
}

# Convert depths to cm for plotting
SOIL_DEPTHS_CMIP6_CM = {model: depth * 100 for model, depth in SOIL_DEPTHS_CMIP6.items()}

MARKER_COLOR = (204/255, 121/255, 167/255)
OBS_MEAN_COLOR = '#4d4d4d'
OBS_SHADE_COLOR = '#cfcfcf'

FIGSIZE = (10.6, 5.5)
PANEL_LETTER_FONTSIZE = 16
AXIS_LABEL_FONTSIZE = 14
TICK_LABEL_FONTSIZE = 13
REGRESSION_TEXT_FONTSIZE = 12
ANNOTATE_FONTSIZE = 12
LEGEND_FONTSIZE = 12

HIST_MERGE_GROUPS = [('D', 'M'), ('G', 'C')]
FUTURE_MERGE_GROUPS = [('B', 'S')]

HIST_LABEL_OFFSETS = {
    'A': (12, 8),
    'B': (-16, 6),
    'C': (0, 14),
    'D': (-16, -12),
    'E': (14, 12),
    'F': (-16, 4),
    'G': (14, -6),
    'H': (-14, -4),
    'I': (14, 6),
    'J': (-14, 6),
    'K': (14, 6),
    'L': (10, -12),
    'M': (-6, -16),
    'N': (-14, -8),
    'O': (0, 10),
    'P': (-12, -12),
    'Q': (12, 14),
    'R': (16, -12),
    'S': (0, 14),
    'T': (0, -14),
    'U': (-16, -2),
    'V': (-16, 2),
    'W': (14, 0)
}

FUTURE_LABEL_OFFSETS = {
    'A': (14, -10),
    'B': (-14, 10),
    'C': (0, -16),
    'D': (14, 10),
    'E': (14, -6),
    'F': (-16, -8),
    'G': (16, -8),
    'H': (-16, -6),
    'I': (16, 6),
    'J': (-16, -10),
    'K': (16, 10),
    'L': (0, 14),
    'M': (14, 14),
    'N': (-8, 16),
    'O': (0, -12),
    'P': (-16, -12),
    'Q': (16, 12),
    'R': (16, -12),
    'S': (-14, 12),
    'T': (0, -14),
    'U': (-14, -14),
    'V': (-14, -6),
    'W': (14, 0)
}

def annotate_letter(ax, x, y, label, offsets_dict):
    dx, dy = offsets_dict.get(label, (0, 0))
    ax.annotate(
        label,
        (x, y),
        xytext=(dx, dy),
        textcoords='offset points',
        fontsize=ANNOTATE_FONTSIZE + 2,
        fontweight='bold',
        ha='center',
        va='center',
        color=MARKER_COLOR
    )

def annotate_group(ax, coords_lookup, members, offsets_dict):
    valid_members = [m for m in members if m in coords_lookup]
    if not valid_members:
        return
    xs = [coords_lookup[m][0] for m in valid_members]
    ys = [coords_lookup[m][1] for m in valid_members]
    centroid_x = sum(xs) / len(xs)
    centroid_y = sum(ys) / len(ys)
    dx = float(np.mean([offsets_dict.get(m, (0, 0))[0] for m in valid_members]))
    dy = float(np.mean([offsets_dict.get(m, (0, 0))[1] for m in valid_members]))
    label = '/'.join(valid_members)
    ax.annotate(
        label,
        (centroid_x, centroid_y),
        xytext=(dx, dy),
        textcoords='offset points',
        fontsize=ANNOTATE_FONTSIZE + 2,
        fontweight='bold',
        ha='center',
        va='center',
        color=MARKER_COLOR
    )

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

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

    for model_name in computed_metrics:
        if model_name in SOIL_DEPTHS_CMIP6:
            metrics = computed_metrics[model_name]
            if not np.isnan(metrics['hist_amplitude']) and not np.isnan(metrics['pct_change']):
                model_depths_for_plot.append(SOIL_DEPTHS_CMIP6_CM[model_name])
                model_hist_amps_for_plot.append(metrics['hist_amplitude'])
                model_pct_changes_for_plot.append(metrics['pct_change'])
                model_names_for_plot.append(model_name)

    if not model_depths_for_plot:
        print("No CMIP6 model data available to plot. Exiting.")
        return

    print(f"\nFound {len(model_depths_for_plot)} CMIP6 models with both computed metrics and soil depth data")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE, sharex=True)
    plt.subplots_adjust(left=0.12, right=0.8, top=0.92, bottom=0.14, wspace=0.32)

    panel_kwargs = dict(fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', ha='left',
                        bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2), color='black')
    ax1.text(0.01, 0.98, '(a)', transform=ax1.transAxes, **panel_kwargs)
    ax2.text(0.01, 0.98, '(b)', transform=ax2.transAxes, **panel_kwargs)

    letters = [chr(ord('A') + i) for i in range(len(model_names_for_plot))]
    coords_hist = [(model_depths_for_plot[i], model_hist_amps_for_plot[i]) for i in range(len(letters))]
    coords_fut = [(model_depths_for_plot[i], model_pct_changes_for_plot[i]) for i in range(len(letters))]
    hist_coord_lookup = {letter: coords_hist[i] for i, letter in enumerate(letters)}
    fut_coord_lookup = {letter: coords_fut[i] for i, letter in enumerate(letters)}

    hist_exclude = {m for grp in HIST_MERGE_GROUPS for m in grp}
    for letter, (x, y) in zip(letters, coords_hist):
        if letter not in hist_exclude:
            annotate_letter(ax1, x, y, letter, HIST_LABEL_OFFSETS)
    for group in HIST_MERGE_GROUPS:
        annotate_group(ax1, hist_coord_lookup, group, HIST_LABEL_OFFSETS)
    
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
    
    ax1.set_xlabel('Top Soil Layer Depth (cm)', fontsize=AXIS_LABEL_FONTSIZE)
    ax1.set_ylabel('Historical Soil Moisture\nSeasonal Amplitude (kg m⁻²)', fontsize=AXIS_LABEL_FONTSIZE, labelpad=4)
    ax1.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE)
    ax1.grid(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_xlim(-0.5, 12)

    y1 = model_hist_amps_for_plot.copy()
    if obs_mean_amp is not None and obs_std_amp is not None:
        y1 += [obs_mean_amp + obs_std_amp, obs_mean_amp - obs_std_amp]
    ymin1, ymax1 = min(y1), max(y1)
    dy1 = ymax1 - ymin1
    ax1.set_ylim(ymin1 - 0.1 * dy1, ymax1 + 0.1 * dy1)

    ax1.text(0.02, 0.02, reg_text_h, transform=ax1.transAxes,
             fontsize=REGRESSION_TEXT_FONTSIZE, va='bottom', ha='left')

    fut_exclude = {m for grp in FUTURE_MERGE_GROUPS for m in grp}
    for letter, (x, y) in zip(letters, coords_fut):
        if letter not in fut_exclude:
            annotate_letter(ax2, x, y, letter, FUTURE_LABEL_OFFSETS)
    for group in FUTURE_MERGE_GROUPS:
        annotate_group(ax2, fut_coord_lookup, group, FUTURE_LABEL_OFFSETS)
    
    if len(model_depths_for_plot)>=2:
        rf = linregress(np.array(model_depths_for_plot), np.array(model_pct_changes_for_plot))
        reg_text_f = f'$R = {rf.rvalue:.2f}$\n$p = {rf.pvalue:.3f}$'
    else:
        reg_text_f = ''
    
    ax2.set_xlabel('Top Soil Layer Depth (cm)', fontsize=AXIS_LABEL_FONTSIZE)
    ax2.set_ylabel('Percentage Change in Mean Soil Moisture (%)', fontsize=AXIS_LABEL_FONTSIZE, labelpad=8)
    ax2.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE)
    ax2.grid(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.set_xlim(-0.5, 12)

    y2 = model_pct_changes_for_plot.copy()
    ymin2, ymax2 = min(y2), max(y2)
    dy2 = ymax2 - ymin2
    ax2.set_ylim(ymin2 - 0.1 * dy2, ymax2 + 0.2 * dy2)
    ax2.text(0.02, 0.02, reg_text_f, transform=ax2.transAxes,
             fontsize=REGRESSION_TEXT_FONTSIZE, va='bottom', ha='left')

    mapping_ax = fig.add_axes([0.82, 0.14, 0.2, 0.72])
    mapping_ax.axis('off')
    lines = [f"{letters[i]}: {model_names_for_plot[i]}" for i in range(len(letters))]
    if lines:
        mapping_ax.text(0, 1.05, 'Model key', transform=mapping_ax.transAxes,
                        fontsize=LEGEND_FONTSIZE, fontweight='bold', ha='left', va='bottom')
        n_cols = 2
        rows = max(1, math.ceil(len(lines) / n_cols))
        y_positions = np.linspace(0.98, 0.02, rows)
        col_offsets = [0.0, 0.76]
        for col_idx in range(n_cols):
            for row_idx, y in enumerate(y_positions):
                idx = col_idx * rows + row_idx
                if idx >= len(lines):
                    continue
                mapping_ax.text(col_offsets[col_idx], y, lines[idx],
                                transform=mapping_ax.transAxes, fontsize=LEGEND_FONTSIZE,
                                va='top', ha='left', color='black')

    # Save figure
    output_file = os.path.join(OUTPUT_DIR, 'figure_4.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0.1)
    print(f"Saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    main() 