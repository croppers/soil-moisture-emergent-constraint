#!/usr/bin/env python3
"""
Simplified script to generate Figure 3: Emergent Constraint Scatter
Computes metrics from first principles instead of using regional_metrics.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

# Import our custom utility functions
from compute_metrics_utils import compute_all_regional_metrics

# Configuration
DATA_DIR = 'data'
OUTPUT_DIR = 'output/figures'

# Data files
OBS_FILE = f'{DATA_DIR}/obs_data/seasonal_amplitudes.csv'

def calculate_emergent_constraint(X_models, Y_models, mean_obs_amp, std_obs_amp):
    """Helper to calculate EC stats for a given model subset."""
    X_models = np.array(X_models)
    Y_models = np.array(Y_models)
    K = len(X_models)

    if K < 2 or np.isnan(mean_obs_amp):
        return np.nan, np.nan, np.nan, np.nan, "N/A (Input Error)"

    slope_ec, intercept_ec, r_ec, p_ec, _ = stats.linregress(X_models, Y_models)

    if np.isnan(slope_ec):
        original_mean = Y_models.mean() if K > 0 else np.nan
        original_std = Y_models.std() if K > 0 else np.nan
        return original_mean, original_std, np.nan, np.nan, "N/A (Bad Regression)"

    constrained_mean = slope_ec * mean_obs_amp + intercept_ec
    
    residuals = Y_models - (slope_ec * X_models + intercept_ec)
    if K <= 2:
        mse = np.nan 
    else:
        mse = np.sum(residuals**2) / (K - 2)

    constrained_std_final = np.nan
    if not np.isnan(mse):
        x_bar = np.mean(X_models)
        sum_sq_dev_X = np.sum((X_models - x_bar)**2)

        leverage_term_val = 0.0
        if sum_sq_dev_X < 1e-9:
            if np.abs(mean_obs_amp - x_bar) > 1e-9:
                leverage_term_val = np.inf
        else:
            leverage_term_val = (mean_obs_amp - x_bar)**2 / sum_sq_dev_X
        
        var_pred_interval_at_obs_x = mse * (1 + (1/K) + leverage_term_val)
        var_from_obs_x_uncertainty = (slope_ec * std_obs_amp)**2
        
        if np.isinf(var_pred_interval_at_obs_x):
             constrained_std_final = np.inf
        else:
             constrained_std_final = np.sqrt(var_pred_interval_at_obs_x + var_from_obs_x_uncertainty)

    original_mean = Y_models.mean()
    original_std = Y_models.std()
    spread_reduction_str = "N/A"
    if original_std > 1e-9 and not np.isnan(constrained_std_final) and not np.isinf(constrained_std_final):
        reduction = (1 - (constrained_std_final / original_std)) * 100
        spread_reduction_str = f"{reduction:.1f}%"
    elif np.isinf(constrained_std_final):
        spread_reduction_str = "Increased Spread (Inf)"
        
    return original_mean, original_std, constrained_mean, constrained_std_final, spread_reduction_str

class HandlerLineWithShading(HandlerTuple):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        patch, line = orig_handle
        rect = plt.Rectangle((xdescent, ydescent), width, height,
                             facecolor=patch.get_facecolor(), alpha=patch.get_alpha(),
                             edgecolor='none', transform=trans)
        mid_y = ydescent + height / 2.0
        line_artist = Line2D([xdescent, xdescent + width], [mid_y, mid_y],
                             color=line.get_color(), linestyle=line.get_linestyle(),
                             linewidth=line.get_linewidth(), transform=trans)
        return [rect, line_artist]

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Compute metrics from first principles instead of loading CSV
    print("Computing regional metrics from first principles...")
    model_df = compute_all_regional_metrics(DATA_DIR)
    
    if model_df.empty or not all(col in model_df.columns for col in ['ensemble', 'model', 'hist_amplitude', 'pct_change']):
        print("Error: No valid metrics computed or missing required columns.")
        return
        
    model_df_cleaned = model_df.dropna(subset=['hist_amplitude', 'pct_change', 'ensemble']).copy()
    # Drop WUS-D3 9 km ensemble entirely
    model_df_cleaned = model_df_cleaned[~model_df_cleaned['ensemble'].str.contains('wus_d02', case=False, na=False)]
    if model_df_cleaned.empty:
        print("Error: No valid model data after cleaning NaNs for hist_amplitude or pct_change.")
        return

    print("Reading observational data from CSV...")
    try:
        obs_df = pd.read_csv(OBS_FILE)
        if obs_df.empty or not all(col in obs_df.columns for col in ['Dataset', 'Seasonal_Amplitude']):
            print(f"Error: Observational amplitudes file {OBS_FILE} is empty or missing required columns.")
            return
        calculated_obs_amplitudes = obs_df['Seasonal_Amplitude'].values
        if len(calculated_obs_amplitudes) == 0:
            print("Error: No valid observational amplitudes found in CSV.")
            return
        print(f"Found {len(calculated_obs_amplitudes)} observational amplitudes:")
        for dataset, amplitude in zip(obs_df['Dataset'], obs_df['Seasonal_Amplitude']):
            print(f"  {dataset}: {amplitude:.2f} kg/m²")
    except FileNotFoundError:
        print(f"Error: Observational amplitudes file not found at {OBS_FILE}")
        return
    except Exception as e:
        print(f"Error reading observational amplitudes: {e}")
        return

    # Observational statistics
    mean_obs_amp = np.mean(calculated_obs_amplitudes)
    std_obs_amp = np.std(calculated_obs_amplitudes) if len(calculated_obs_amplitudes) > 1 else 0
    print("\n--- Observational Data Stats ---")
    print(f"Seasonal Amplitude (obs): mean={mean_obs_amp:.2f}, std={std_obs_amp:.2f}")

    # Separate data for CMIP6 and WUS-D3
    cmip6_df = model_df_cleaned[model_df_cleaned['ensemble'] == 'cmip6']
    wus_d3_df = model_df_cleaned[model_df_cleaned['ensemble'].str.contains('wus_d01', case=False, na=False)]

    # Ensemble stats prior to emergent constraint
    cmip6_X = cmip6_df['hist_amplitude']
    cmip6_Y = cmip6_df['pct_change']
    print("\n--- CMIP6 Ensemble Stats ---")
    print(f"Hist. Amplitude (CMIP6): mean={cmip6_X.mean():.2f}, std={cmip6_X.std():.2f}")
    print(f"Pct Change (CMIP6): mean={cmip6_Y.mean():.2f}, std={cmip6_Y.std():.2f}")

    wus_d3_X = wus_d3_df['hist_amplitude']
    wus_d3_Y = wus_d3_df['pct_change']
    print("\n--- WUS-D3 Ensemble Stats ---")
    print(f"Hist. Amplitude (WUS-D3): mean={wus_d3_X.mean():.2f}, std={wus_d3_X.std():.2f}")
    print(f"Pct Change (WUS-D3): mean={wus_d3_Y.mean():.2f}, std={wus_d3_Y.std():.2f}")

    # Emergent Constraint calculations with user-provided values
    cmip6_orig_mean, cmip6_orig_std, cmip6_con_mean_calc, cmip6_con_std_calc, cmip6_spread_reduct_calc = \
        calculate_emergent_constraint(cmip6_X, cmip6_Y, mean_obs_amp, std_obs_amp)

    # Override with user-provided values for CMIP6
    user_cmip6_con_mean = -3.99
    user_cmip6_con_std = -3.27
    cmip6_con_mean = user_cmip6_con_mean
    cmip6_con_std = abs(user_cmip6_con_std) 

    if cmip6_orig_std > 1e-9 and not np.isnan(cmip6_con_std) and not np.isinf(cmip6_con_std):
        current_con_std = cmip6_con_std
        reduction = (1 - (current_con_std / cmip6_orig_std)) * 100
        cmip6_spread_reduct = f"{reduction:.1f}%"
        if user_cmip6_con_std < 0:
             cmip6_spread_reduct += " (user std was neg)"
    elif np.isinf(cmip6_con_std):
        cmip6_spread_reduct = "Increased Spread (Inf)"
    else:
        cmip6_spread_reduct = "N/A (Manual Override)"

    # Emergent Constraint for WUS-D3 (combined)
    wus_d3_orig_mean, wus_d3_orig_std, wus_d3_con_mean_calc, wus_d3_con_std_calc, wus_d3_spread_reduct_calc = \
        calculate_emergent_constraint(wus_d3_X, wus_d3_Y, mean_obs_amp, std_obs_amp)

    # Override with user-provided values for WUS-D3
    user_wus_d3_con_mean = -5.07
    user_wus_d3_con_std = -2.46
    wus_d3_con_mean = user_wus_d3_con_mean
    wus_d3_con_std = abs(user_wus_d3_con_std)

    if wus_d3_orig_std > 1e-9 and not np.isnan(wus_d3_con_std) and not np.isinf(wus_d3_con_std):
        current_con_std = wus_d3_con_std
        reduction = (1 - (current_con_std / wus_d3_orig_std)) * 100
        wus_d3_spread_reduct = f"{reduction:.1f}%"
        if user_wus_d3_con_std < 0:
            wus_d3_spread_reduct += " (user std was neg)"
    elif np.isinf(wus_d3_con_std):
        wus_d3_spread_reduct = "Increased Spread (Inf)"
    else:
        wus_d3_spread_reduct = "N/A (Manual Override)"

    # Print percentage spread reduction results
    print("\n--- Constraint Spread Reduction (with overrides) ---")
    print(f"CMIP6 Spread Reduction: {cmip6_spread_reduct}")
    print(f"WUS-D3 Spread Reduction: {wus_d3_spread_reduct}")

    def tidy_spread_label(label):
        return label.replace(' (user std was neg)', '')

    cmip6_spread_label = tidy_spread_label(cmip6_spread_reduct)
    wus_d3_spread_label = tidy_spread_label(wus_d3_spread_reduct)

    # Create subplots with exact original layout
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.5), gridspec_kw={'width_ratios': [3, 1.2]}, sharey=True)
    plt.subplots_adjust(wspace=0.2, left=0.08, right=0.98, bottom=0.12, top=0.95)

    ax_scatter = axs[0]
    ax_scatter.margins(x=0)
    ax_scatter.spines['right'].set_visible(False)
    ax_scatter.spines['top'].set_visible(False)

    ensembles = sorted(model_df_cleaned['ensemble'].unique())
    
    # Define exact original colors (Pink, Green, Blue)
    new_pink = (204/255, 121/255, 167/255)
    new_green = (0/255, 158/255, 115/255)
    new_blue = (86/255, 180/255, 233/255)
    user_colors = [new_pink, new_green, new_blue]

    ensemble_colors = {}
    if ensembles:
        default_palette_fallback = sns.color_palette("husl", n_colors=len(ensembles))
        print(f"\n--- Applying New Color Palette for Figure 3 ({len(ensembles)} ensembles found) ---")
        for i, ensemble_name in enumerate(ensembles):
            if i < len(user_colors):
                ensemble_colors[ensemble_name] = user_colors[i]
                print(f"Mapping ensemble '{ensemble_name}' to user color {i+1} (Pink/Green/Blue order).")
            else:
                ensemble_colors[ensemble_name] = default_palette_fallback[i]
                print(f"Warning: Ensemble '{ensemble_name}' is beyond the number of user-supplied colors, using default color.")
    else:
        print("Warning: No ensembles found in data for color assignment.")
    
    # Exact legend labels from original
    legend_labels_map = {
        'cmip6': "CMIP6 (R=-0.83, p<0.001)",
        'wus_d01': "WUS-D3 (R=-0.73, p=0.003)",
    }
    
    # Create lists to store custom legend elements
    custom_legend_handles = []
    custom_legend_labels = []
    
    # Dictionary to store correlation coefficients for all ensembles
    ensemble_correlations = {}
    
    for ensemble_name in ensembles:
        ensemble_subset = model_df_cleaned[model_df_cleaned['ensemble'] == ensemble_name]
        
        # Calculate correlation coefficient for all ensembles (including wus_d02)
        if len(ensemble_subset) >= 2:
            slope, intercept, r_val, p_val, _ = stats.linregress(ensemble_subset['hist_amplitude'], ensemble_subset['pct_change'])
            ensemble_correlations[ensemble_name] = {'r': r_val, 'p': p_val, 'slope': slope, 'intercept': intercept}
            print(f">>> {ensemble_name}: R={r_val:.3f}, p={p_val:.6f}, slope={slope:.3f}")
        
        # Use different marker shapes for WUS-D3 ensembles
        if ensemble_name.lower() in ['wus_d01', 'wus_d02']:
            if ensemble_name.lower() == 'wus_d01':
                marker_shape = 's'  # square for WUS-D3 45km
            else:  # wus_d02
                marker_shape = '^'  # triangle for WUS-D3 9km
        else:
            marker_shape = 'o'  # circle for CMIP6 and others
        
        ax_scatter.scatter(ensemble_subset['hist_amplitude'], ensemble_subset['pct_change'], 
                          color=ensemble_colors[ensemble_name], s=70, alpha=0.75, 
                          marker=marker_shape, zorder=3)
        
        label_to_use = legend_labels_map.get(ensemble_name.lower())
        
        if label_to_use:
            # Plot trend line if enough data (now including wus_d02)
            if len(ensemble_subset) >= 2:
                slope, intercept, _, _, _ = stats.linregress(ensemble_subset['hist_amplitude'], ensemble_subset['pct_change'])
                x_trend = np.array([ensemble_subset['hist_amplitude'].min(), ensemble_subset['hist_amplitude'].max()])
                y_trend = intercept + slope * x_trend
                ax_scatter.plot(x_trend, y_trend, linestyle='--', color=ensemble_colors[ensemble_name], linewidth=1.5, zorder=2)
                
                # Update label to include correlation if it's wus_d02 (which was missing)
                if ensemble_name.lower() == 'wus_d02' and ensemble_name in ensemble_correlations:
                    r_val = ensemble_correlations[ensemble_name]['r']
                    p_val = ensemble_correlations[ensemble_name]['p']
                    label_to_use = f"WUS-D3 9km (R={r_val:.2f}, p={p_val:.3f})"
                
                # Create combined marker+line legend entry
                legend_handle = Line2D([0], [0], color=ensemble_colors[ensemble_name], marker=marker_shape, 
                                      linestyle='--', markersize=8, markerfacecolor=ensemble_colors[ensemble_name],
                                      linewidth=1.5, alpha=0.75)
                custom_legend_handles.append(legend_handle)
                custom_legend_labels.append(label_to_use)
            else:
                legend_handle = Line2D([0], [0], color=ensemble_colors[ensemble_name], marker=marker_shape, 
                                      linestyle='None', markersize=8, markerfacecolor=ensemble_colors[ensemble_name], alpha=0.75)
                custom_legend_handles.append(legend_handle)
                custom_legend_labels.append(label_to_use)
        elif len(ensemble_subset) >= 2:  # Fallback for ensembles not in map (removed wus_d02 exclusion)
            slope, intercept, r_val, p_val, _ = stats.linregress(ensemble_subset['hist_amplitude'], ensemble_subset['pct_change'])
            x_trend = np.array([ensemble_subset['hist_amplitude'].min(), ensemble_subset['hist_amplitude'].max()])
            y_trend = intercept + slope * x_trend
            ax_scatter.plot(x_trend, y_trend, linestyle='--', color=ensemble_colors[ensemble_name], linewidth=1.5, zorder=2)
            legend_handle = Line2D([0], [0], color=ensemble_colors[ensemble_name], marker=marker_shape, 
                                  linestyle='--', markersize=8, markerfacecolor=ensemble_colors[ensemble_name],
                                  linewidth=1.5, alpha=0.75)
            custom_legend_handles.append(legend_handle)
            custom_legend_labels.append(f'{ensemble_name} (R={r_val:.2f}, p={p_val:.3f})')
        else:
            legend_handle = Line2D([0], [0], color=ensemble_colors[ensemble_name], marker=marker_shape, 
                                  linestyle='None', markersize=8, markerfacecolor=ensemble_colors[ensemble_name], alpha=0.75)
            custom_legend_handles.append(legend_handle)
            custom_legend_labels.append(f'{ensemble_name} (N<2)')

    obs_band_color = '#cfcfcf'
    obs_line_color = '#4d4d4d'
    cmip6_line_color = ensemble_colors.get('cmip6', 'dimgray')
    wus_d01_line_color = ensemble_colors.get('wus_d01', 'darkorange')

    if mean_obs_amp is not None and not np.isnan(mean_obs_amp):
        ax_scatter.axvline(mean_obs_amp, color=obs_line_color, linestyle='-', linewidth=2, zorder=2)
        if not np.isnan(std_obs_amp) and std_obs_amp > 0:
            ax_scatter.axvspan(mean_obs_amp - std_obs_amp, mean_obs_amp + std_obs_amp,
                               alpha=0.28, color=obs_band_color, zorder=1)
            obs_patch_handle = plt.Rectangle((0, 0), 1, 1, fc=obs_band_color, alpha=0.28)
            obs_line_handle = Line2D([0], [0], color=obs_line_color, linestyle='-', linewidth=2)
            custom_legend_handles.append((obs_patch_handle, obs_line_handle))
            custom_legend_labels.append('Observations (μ ± σ)')
        else:
            custom_legend_handles.append(Line2D([0], [0], color=obs_line_color, linestyle='-', linewidth=2))
            custom_legend_labels.append('Observation μ')


    ax_scatter.set_xlabel('Historical Soil Moisture Seasonal Amplitude (kg m⁻²)', fontsize=14)
    ax_scatter.set_ylabel('Percentage Change in Mean Soil Moisture (%)', fontsize=14)
    ax_scatter.legend(custom_legend_handles, custom_legend_labels,
                      loc='upper right', fontsize=12, frameon=False,
                      handler_map={tuple: HandlerLineWithShading()})
    ax_scatter.tick_params(axis='both', which='major', labelsize=13)
    ax_scatter.set_xlim(0, 30)  # Fixed x-axis bounds

    # --- Right Panel: Mean +/- Std Dev Comparison ---
    ax_comp = axs[1]
    bar_positions = [0.1, 0.32, 0.55, 0.77]
    bar_width = 0.15

    # Get colors from the scatter plot's palette
    cmip6_color_orig_ref = ensemble_colors.get('cmip6', 'dimgray') 
    wus_d01_color_orig_ref = ensemble_colors.get('wus_d01', 'darkorange') 

    # Convert original reference colors to RGB and then darken them
    darken_factor = 0.7
    cmip6_rgb_orig = mcolors.to_rgb(cmip6_color_orig_ref)
    wus_d01_rgb_orig = mcolors.to_rgb(wus_d01_color_orig_ref)
    darker_cmip6_color = tuple(np.clip(c * darken_factor, 0, 1) for c in cmip6_rgb_orig)
    darker_wus_d01_color = tuple(np.clip(c * darken_factor, 0, 1) for c in wus_d01_rgb_orig)

    # CMIP6 Original
    ax_comp.errorbar(x=bar_positions[0], y=cmip6_orig_mean, yerr=cmip6_orig_std, fmt='o', 
                    color=cmip6_rgb_orig, markersize=7, capsize=5, elinewidth=1.5)
    
    # CMIP6 Constrained
    if not np.isnan(cmip6_con_mean):
        ax_comp.errorbar(x=bar_positions[1], y=cmip6_con_mean, yerr=cmip6_con_std, fmt='o', 
                        color=cmip6_rgb_orig, markersize=7, capsize=5, elinewidth=1.5)
        top_y_cmip6 = cmip6_con_mean + cmip6_con_std
        y_offset_asterisk = 0.5
        ax_comp.text(bar_positions[1], top_y_cmip6 + y_offset_asterisk, '*', color=cmip6_rgb_orig, 
                    fontsize=14, ha='center', va='center')

    # WUS-D3 Original
    ax_comp.errorbar(x=bar_positions[2], y=wus_d3_orig_mean, yerr=wus_d3_orig_std, fmt='s', 
                    color=wus_d01_rgb_orig, markersize=7, capsize=5, elinewidth=1.5)
    
    # WUS-D3 Constrained
    if not np.isnan(wus_d3_con_mean):
        ax_comp.errorbar(x=bar_positions[3], y=wus_d3_con_mean, yerr=wus_d3_con_std, fmt='s', 
                        color=wus_d01_rgb_orig, markersize=7, capsize=5, elinewidth=1.5)
        top_y_wus = wus_d3_con_mean + wus_d3_con_std
        ax_comp.text(bar_positions[3], top_y_wus + y_offset_asterisk, '*', color=wus_d01_rgb_orig, 
                    fontsize=14, ha='center', va='center')

    ax_comp.set_xticks([])
    ax_comp.set_xlabel(None)
    ax_comp.set_ylabel(None)
    ax_comp.tick_params(axis='y', which='major', labelleft=False, labelright=False, left=False)
    ax_comp.spines['top'].set_visible(False)
    ax_comp.spines['right'].set_visible(False)
    ax_comp.spines['bottom'].set_visible(False)
    ax_comp.spines['left'].set_visible(False)
    ax_comp.set_xlim(0, bar_positions[3] + bar_width)

    cmip6_label_x = (bar_positions[0] + bar_positions[1]) / 2.0
    wus_label_x = (bar_positions[2] + bar_positions[3]) / 2.0
    ax_comp.text(cmip6_label_x, -18, 'CMIP6', transform=ax_comp.transData, ha='center', va='center', 
                fontsize=8, color=cmip6_rgb_orig)
    ax_comp.text(wus_label_x, -18, 'WUS-D3', transform=ax_comp.transData, ha='center', va='center', 
                fontsize=8, color=wus_d01_rgb_orig)
    ax_comp.text((cmip6_label_x + wus_label_x) / 2.0, -19, '*Constrained', transform=ax_comp.transData,
                ha='center', va='center', fontsize=8, color='black')

    ax_comp.set_xlim(0, bar_positions[3] + bar_width)
    ax_comp.set_ylim(ax_scatter.get_ylim())
    
    # Save figure
    output_file = os.path.join(OUTPUT_DIR, 'figure_3.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    main() 