#!/usr/bin/env python3
"""
Simplified script to generate Figure S2: Synthetic Soil Bucket Model Analysis
Based on the original synthetic_soil.py - Rodríguez‑Entekhabi style soil‑moisture models
Experiment: add +1 mm day⁻¹ to evaporation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

# Configuration
OUTPUT_DIR = 'output/figures_supplemental'

# Set global font sizes
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'figure.titlesize': 18
})

def run_simulation(seed=None, n_steps=3650):
    """Run both models with baseline and extra evaporation."""
    if seed is not None:
        np.random.seed(seed)
    
    # Geometric rainfall generator (depths in millimetres, including zeroes)
    p_geom = 0.40                           # success prob.
    rain_mm = (np.random.geometric(p_geom, size=n_steps) - 1).astype(float)
    infil_m = rain_mm / 1000.0               # rainfall → infiltration, metres

    # Extra surface‑evaporation flux variants
    E_add_mm = 1.0                            # +1 mm day⁻¹
    E_add_m = E_add_mm / 1000.0              # metres per day
    E_base_mm = 0.0                            # baseline (no extra evap)
    E_base_m = E_base_mm / 1000.0             # metres per day

    # Model parameters
    # Single‑layer (bucket) parameters
    n = 0.45
    Z_single = 0.10                # bucket depth (m)
    C_single = n * Z_single        # storage "capacitance" (m water)
    r_loss = 1.0 / 365.0         # linear loss rate (m day⁻¹)

    # Two‑layer parameters (each layer 5 cm)
    Z_top, Z_bot = 0.05, 0.05
    C_top, C_bot = n * Z_top, n * Z_bot
    r_top = 1.0 / 365.0           # fast surface loss (m day⁻¹)
    r_bot = 0.1 / 365.0           # slow deep loss   (m day⁻¹)
    k_vert = 0.5 / 365.0           # vertical conductance (m day⁻¹)

    # Time step
    dt = 1.0                       # time‑step, days

    # Run single‑layer models (baseline and +1 mm evap)
    s_single_base = np.zeros(n_steps)
    s_single_plus = np.zeros(n_steps)

    # Baseline model (no extra evap)
    s_base = 0.30                       # initial saturation guess
    for t in range(n_steps):
        dsdt = (-r_loss * s_base        # linear losses
                - E_base_m              # no extra evaporation
                + infil_m[t]) / C_single
        s_base += dt * dsdt
        s_base = np.clip(s_base, 0.0, 1.0)
        s_single_base[t] = s_base

    # Model with extra evap
    s_plus = 0.30                      # initial saturation guess
    for t in range(n_steps):
        dsdt = (-r_loss * s_plus       # linear losses
                - E_add_m              # extra evaporation
                + infil_m[t]) / C_single
        s_plus += dt * dsdt
        s_plus = np.clip(s_plus, 0.0, 1.0)
        s_single_plus[t] = s_plus

    # Run two‑layer models (baseline and +1 mm evap on top layer only)
    # Baseline model arrays
    s1_base_arr = np.zeros(n_steps)     # top layer
    s2_base_arr = np.zeros(n_steps)     # bottom layer
    # Extra evap model arrays
    s1_plus_arr = np.zeros(n_steps)     # top layer
    s2_plus_arr = np.zeros(n_steps)     # bottom layer

    # Baseline model (no extra evap)
    s1_base, s2_base = 0.30, 0.40       # initial guesses
    for t in range(n_steps):
        I = infil_m[t]
        ds1dt = (-r_top * s1_base - E_base_m + k_vert * (s2_base - s1_base) + I) / C_top
        ds2dt = (-r_bot * s2_base + k_vert * (s1_base - s2_base)) / C_bot
        s1_base += dt * ds1dt
        s2_base += dt * ds2dt
        s1_base, s2_base = np.clip([s1_base, s2_base], 0.0, 1.0)
        s1_base_arr[t], s2_base_arr[t] = s1_base, s2_base

    # Model with extra evap
    s1_plus, s2_plus = 0.30, 0.40       # initial guesses
    for t in range(n_steps):
        I = infil_m[t]
        ds1dt = (-r_top * s1_plus - E_add_m + k_vert * (s2_plus - s1_plus) + I) / C_top
        ds2dt = (-r_bot * s2_plus + k_vert * (s1_plus - s2_plus)) / C_bot
        s1_plus += dt * ds1dt
        s2_plus += dt * ds2dt
        s1_plus, s2_plus = np.clip([s1_plus, s2_plus], 0.0, 1.0)
        s1_plus_arr[t], s2_plus_arr[t] = s1_plus, s2_plus

    s_avg_base = 0.5 * (s1_base_arr + s2_base_arr)   # depth‑average (equal thickness)
    s_avg_plus = 0.5 * (s1_plus_arr + s2_plus_arr)   # depth‑average (equal thickness)

    # Calculate mean values
    mean_single_base = s_single_base.mean()
    mean_single_plus = s_single_plus.mean()
    mean_two_base = s_avg_base.mean()
    mean_two_plus = s_avg_plus.mean()
    
    # Calculate percent declines
    single_pct_decline = (mean_single_base - mean_single_plus) / mean_single_base * 100
    two_pct_decline = (mean_two_base - mean_two_plus) / mean_two_base * 100
    
    results = {
        'rain_mm': rain_mm,
        's_single_base': s_single_base,
        's_single_plus': s_single_plus,
        's_avg_base': s_avg_base,
        's_avg_plus': s_avg_plus,
        'mean_single_base': mean_single_base,
        'mean_single_plus': mean_single_plus,
        'mean_two_base': mean_two_base,
        'mean_two_plus': mean_two_plus,
        'single_pct_decline': single_pct_decline,
        'two_pct_decline': two_pct_decline
    }
    
    return results

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Run the main simulation
    np.random.seed(42)           # reproducible for main plot
    results = run_simulation(seed=42)

    # Extract key results for the main plot
    rain_mm = results['rain_mm']
    s_single_base = results['s_single_base']
    s_single_plus = results['s_single_plus']
    s_avg_base = results['s_avg_base']
    s_avg_plus = results['s_avg_plus']
    mean_single_base = results['mean_single_base']
    mean_single_plus = results['mean_single_plus']
    mean_two_base = results['mean_two_base']
    mean_two_plus = results['mean_two_plus']
    single_pct_decline = results['single_pct_decline']
    two_pct_decline = results['two_pct_decline']

    # Run multiple simulations to get distribution of declines
    print("Running 100 simulations with different rainfall sequences...")
    single_declines = []
    two_declines = []

    for i in tqdm(range(100)):
        sim_results = run_simulation(seed=i+1000)  # Different seed each time
        single_declines.append(sim_results['single_pct_decline'])
        two_declines.append(sim_results['two_pct_decline'])

    # Create the figure with 3 panels
    # Setup figure with gridspec
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1])

    # Convert RGB values to 0-1 range for matplotlib
    BLUE = (0/255, 114/255, 178/255)  # (0, 114, 178)
    ORANGE = (230/255, 159/255, 0/255)  # (230, 159, 0)

    # Create time index for plotting
    startdate = "2000-01-01"
    n_steps = len(s_single_base)
    # Limit the time index to 10 years for visualization
    time_index = pd.date_range(start=startdate, periods=n_steps, freq="D")
    # Add year markers to x-axis
    years = np.arange(2000, 2010+1)  # 2000 to 2010 inclusive (10 years)

    # Create first two panels on the left (as before)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time_index, s_single_base * 100, color=BLUE, alpha=0.7, label="Single-Layer")
    TWO_LAYER_LABEL = "Two-Layer, Depth-Averaged (0-10cm)"
    ax1.plot(time_index, s_avg_base * 100, color=ORANGE, alpha=0.7, label=TWO_LAYER_LABEL)
    ax1.set_ylabel("Soil Moisture (kg m⁻²)", fontsize=15)
    # Add panel label (a)
    ax1.text(0.02, 0.88, "(a)", transform=ax1.transAxes, fontsize=16, fontweight='bold')
    ax1.set_xticklabels([])  # Remove x-axis tick labels from top panel
    # Add mean values text to top panel
    ax1.text(0.98, 0.95, f"Single-Layer: $\\mu = {mean_single_base * 100:.1f}$ kg m⁻²\nTwo-Layer depth-avg: $\\mu = {mean_two_base * 100:.1f}$ kg m⁻²", 
            transform=ax1.transAxes, ha='right', va='top', fontsize=13,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))
    ax1.grid(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.tick_params(axis='y', labelsize=13)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(time_index, s_single_plus * 100, color=BLUE, alpha=0.7, label="Single-Layer")
    ax2.plot(time_index, s_avg_plus * 100, color=ORANGE, alpha=0.7, label=TWO_LAYER_LABEL)
    ax2.set_ylabel("Soil Moisture (kg m⁻²)", fontsize=15)
    # Add panel label (b)
    ax2.text(0.02, 0.88, "(b)", transform=ax2.transAxes, fontsize=16, fontweight='bold')
    # Panel subtitle
    ax2.set_title("Added Evaporation (+1 mm/day)", fontsize=16, pad=10)
    # Add mean values text to bottom panel
    ax2.text(0.98, 0.95, f"Single-Layer: $\\mu = {mean_single_plus * 100:.1f}$ kg m⁻² (-{single_pct_decline:.1f}%)\nTwo-Layer depth-avg: $\\mu = {mean_two_plus * 100:.1f}$ kg m⁻² (-{two_pct_decline:.1f}%)", 
            transform=ax2.transAxes, ha='right', va='top', fontsize=13,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))
    ax2.grid(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.tick_params(axis='y', labelsize=13)

    # Add year ticks on the x-axis for the bottom panel
    year_ticks = [pd.Timestamp(f"{year}-01-01") for year in years]
    ax2.set_xticks(year_ticks)
    ax2.set_xticklabels([str(year) for year in years], rotation=45)
    # Only keep every other year label to avoid crowding
    for i, label in enumerate(ax2.xaxis.get_ticklabels()):
        if i % 2 != 0:  # Hide odd-indexed labels
            label.set_visible(False)

    # Create the new third panel on the right
    ax3 = fig.add_subplot(gs[:, 1])  # Spans both rows
    ax3.scatter(np.ones(len(single_declines)), single_declines, color=BLUE, alpha=0.3, label="Single-Layer")
    ax3.scatter(np.ones(len(two_declines))*2, two_declines, color=ORANGE, alpha=0.3, label=TWO_LAYER_LABEL)

    # Add boxplots
    positions = [1, 2]
    ax3.boxplot([single_declines, two_declines], positions=positions, widths=0.5, 
               patch_artist=True, boxprops=dict(facecolor='lightgray', alpha=0.3),
               medianprops=dict(color='black', linewidth=1.5))

    # Add individual points for main simulation
    ax3.scatter(1, single_pct_decline, color=BLUE, s=100, edgecolor='black', zorder=10)
    ax3.scatter(2, two_pct_decline, color=ORANGE, s=100, edgecolor='black', zorder=10)

    # Adjust third panel
    ax3.set_xlim(0.5, 2.5)
    ax3.set_xticks([1, 2])
    ax3.set_xticklabels(["Single-Layer", "Two-Layer"], fontsize=14)
    ax3.set_ylabel("Percent Decrease in Mean Soil Moisture (%)", fontsize=15)
    # Remove gridlines and spines for panel c
    ax3.grid(False)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    # Add panel label (c)
    ax3.text(0.07, 0.95, "(c)", transform=ax3.transAxes, fontsize=16, fontweight='bold')

    # Add a legend for the timeseries plots
    single_layer_line, = plt.plot([], [], color=BLUE, label="Single-Layer")
    two_layer_line, = plt.plot([], [], color=ORANGE, label=TWO_LAYER_LABEL)
    fig.legend(handles=[single_layer_line, two_layer_line], 
              loc='lower center', bbox_to_anchor=(0.33, 0.01),
              ncol=2, frameon=False, fontsize=14)

    plt.tight_layout(rect=[0, 0.04, 1, 1])  # Leave space at bottom for legend

    # Print summary statistics
    print("\n=== Long-term mean relative saturation ===")
    print(f"Single-Layer baseline:      {mean_single_base:.3f}")
    print(f"Single-Layer +1 mm evap:    {mean_single_plus:.3f}")
    print(f"Two-Layer depth-average baseline:   {mean_two_base:.3f}")
    print(f"Two-Layer depth-average +1 mm evap: {mean_two_plus:.3f}")

    print("\n=== Percent decrease statistics ===")
    print(f"Single-Layer percent decrease: mean={np.mean(single_declines):.1f}%, std={np.std(single_declines):.1f}%")
    print(f"Two-Layer depth-average percent decrease: mean={np.mean(two_declines):.1f}%, std={np.std(two_declines):.1f}%")

    # Save figure
    output_file = os.path.join(OUTPUT_DIR, 'figure_s2.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    main() 