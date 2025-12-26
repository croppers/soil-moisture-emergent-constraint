#!/usr/bin/env python3
"""
Simplified script to generate Figure S5: d01 percentage change with fixed ranges
Based on the original plot_figure_s5_fixed_ranges.py
"""

import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Configuration
DATA_DIR = 'data'
OUTPUT_DIR = 'output/figures_supplemental'

# Data files
NON_BC_FILE = f'{DATA_DIR}/percentage_change_data/wus_d3/pct_change_d01.nc'
BC_FILE = f'{DATA_DIR}/percentage_change_data/wus_d3_bc/pct_change_d01_bc.nc'
VAR_NAME = 'sm_pct_change'

# Plot settings
PLOT_EXTENT = [-125, -95, 25, 50]  # Focus on WUS

# Colormaps (Consistent with Figure 1)
MEAN_CMAP = 'BrBG'
STD_CMAP = 'Oranges'

# Fixed colorbar ranges (same as Figure 1)
FIXED_MEAN_VMIN = -20
FIXED_MEAN_VMAX = 20
FIXED_STD_VMIN = 0
FIXED_STD_VMAX = 10

# Font sizes
TITLE_FONTSIZE = 12
CBAR_LABEL_FONTSIZE = 10
TICK_LABEL_FONTSIZE = 9
PANEL_LETTER_FONTSIZE = 12

# Path to original WUS d01 coordinates
WUS_COORD_DIR = os.path.join(DATA_DIR, 'model_data', 'wus_d3', 'coords')

def plot_map_panel_s5(ax, data_array, title, cmap, cbar_label, vmin, vmax, is_std_dev=False, panel_letter='', lat_coords=None, lon_coords=None):
    """Helper function to plot a single map panel with fixed colorbar ranges."""
    if data_array is None or data_array.isnull().all():
        ax.text(0.5, 0.5, 'Data not available', horizontalalignment='center', 
                verticalalignment='center', transform=ax.transAxes, fontsize=10)
        # Remove figure subtitles by not setting ax title
        # ax.set_title(title, fontsize=TITLE_FONTSIZE)
        if panel_letter:
            ax.text(0.02, 0.98, panel_letter, transform=ax.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                    fontweight='bold', va='top', ha='left',
                    bbox=dict(facecolor='white', edgecolor='none', pad=2))
        ax.set_xticks([]); ax.set_yticks([])
        return None

    # Handle coordinates
    if lat_coords is not None and lon_coords is not None:
        mesh = ax.pcolormesh(lon_coords, lat_coords, data_array.data, cmap=cmap, 
                            vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), 
                            zorder=2, shading='auto')
    else:
        # Try to use data coordinates
        lon_coord_name = 'lon' if 'lon' in data_array.coords else 'longitude'
        lat_coord_name = 'lat' if 'lat' in data_array.coords else 'latitude'
        
        if lat_coord_name in data_array.coords and lon_coord_name in data_array.coords:
            mesh = data_array.plot.pcolormesh(ax=ax, x=lon_coord_name, y=lat_coord_name, cmap=cmap, 
                                              vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), 
                                              add_colorbar=False, zorder=2, shading='auto')
        else:
            print(f"Warning: Could not find standard lat/lon coords for '{title}'")
            mesh = data_array.plot.pcolormesh(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
                                              transform=ccrs.PlateCarree(), add_colorbar=False, 
                                              zorder=2, shading='auto')

    # Add geographic features
    ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.8, zorder=3)
    ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.6, edgecolor='dimgray', zorder=3)
    ax.add_feature(cfeature.STATES, linestyle='-', linewidth=0.4, edgecolor='gray', zorder=3)

    # Remove figure subtitles by not setting ax title
    # ax.set_title(title, fontsize=TITLE_FONTSIZE)
    if panel_letter:
        ax.text(0.02, 0.98, panel_letter, transform=ax.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                fontweight='bold', va='top', ha='left', zorder=10,
                bbox=dict(facecolor='white', edgecolor='none', pad=2))
    return mesh

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating Figure S5...")
    print(f"  Mean range: [{FIXED_MEAN_VMIN}, {FIXED_MEAN_VMAX}]")
    print(f"  Std Dev range: [{FIXED_STD_VMIN}, {FIXED_STD_VMAX}]")

    # Load Data
    try:
        ds_non_bc = xr.open_dataset(NON_BC_FILE, engine='h5netcdf')
        da_non_bc = ds_non_bc[VAR_NAME]
        # Try to get coordinates from file
        lon_non_bc = ds_non_bc.get('lon', ds_non_bc.get('longitude', None))
        lat_non_bc = ds_non_bc.get('lat', ds_non_bc.get('latitude', None))
        print(f"  Loaded Non-BC data: {da_non_bc.shape}")
    except Exception as e:
        print(f"Error loading Non-BC data from {NON_BC_FILE}: {e}")
        da_non_bc = None
        lat_non_bc, lon_non_bc = None, None

    try:
        ds_bc = xr.open_dataset(BC_FILE, engine='h5netcdf')
        da_bc = ds_bc[VAR_NAME]
        print(f"  Loaded BC data: {da_bc.shape}")
    except Exception as e:
        print(f"Error loading BC data from {BC_FILE}: {e}")
        da_bc = None

    # Load d01 coordinates from npy files (needed for BC data)
    try:
        lat_coords_d01 = np.load(os.path.join(WUS_COORD_DIR, f'lat_values_d01.npy'))
        lon_coords_d01 = np.load(os.path.join(WUS_COORD_DIR, f'lon_values_d01.npy'))
        print(f"  Loaded d01 coordinates: lat {lat_coords_d01.shape}, lon {lon_coords_d01.shape}")
    except FileNotFoundError:
        print(f"Error: Coordinate files not found in {WUS_COORD_DIR}")
        lat_coords_d01, lon_coords_d01 = None, None

    # Calculate Ensemble Means and Std Devs
    mean_non_bc = da_non_bc.mean(dim='model', skipna=True) if da_non_bc is not None else None
    std_non_bc = da_non_bc.std(dim='model', skipna=True) if da_non_bc is not None else None
    mean_bc = da_bc.mean(dim='model', skipna=True) if da_bc is not None else None
    std_bc = da_bc.std(dim='model', skipna=True) if da_bc is not None else None

    # Debug: Print data ranges
    if mean_non_bc is not None:
        print(f"  Non-BC mean range: [{mean_non_bc.min().item():.2f}, {mean_non_bc.max().item():.2f}]")
    if mean_bc is not None:
        print(f"  BC mean range: [{mean_bc.min().item():.2f}, {mean_bc.max().item():.2f}]")
    if std_non_bc is not None:
        print(f"  Non-BC std range: [{std_non_bc.min().item():.2f}, {std_non_bc.max().item():.2f}]")
    if std_bc is not None:
        print(f"  BC std range: [{std_bc.min().item():.2f}, {std_bc.max().item():.2f}]")
        
    # Create Plot
    fig = plt.figure(figsize=(10, 9))
    gs = gridspec.GridSpec(2, 2, hspace=0.1, wspace=0.1)

    # Create axes with cartopy projection
    ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    ax3 = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
    ax4 = fig.add_subplot(gs[1, 1], projection=ccrs.PlateCarree())

    panel_letters = ['(a)', '(b)', '(c)', '(d)']

    # Plot Means with FIXED ranges
    mesh1 = plot_map_panel_s5(ax1, mean_non_bc, 'Non-BC Mean Change', MEAN_CMAP, '% Change',
                              vmin=FIXED_MEAN_VMIN, vmax=FIXED_MEAN_VMAX, panel_letter=panel_letters[0], 
                              lat_coords=lat_non_bc, lon_coords=lon_non_bc)
    # Add subtitle
    ax1.set_title('No-BC', fontsize=TITLE_FONTSIZE)
    mesh2 = plot_map_panel_s5(ax2, mean_bc, 'BC Mean Change', MEAN_CMAP, '% Change',
                              vmin=FIXED_MEAN_VMIN, vmax=FIXED_MEAN_VMAX, panel_letter=panel_letters[1],
                              lat_coords=lat_coords_d01, lon_coords=lon_coords_d01)
    ax2.set_title('BC', fontsize=TITLE_FONTSIZE)

    # Plot Std Devs with FIXED ranges
    mesh3 = plot_map_panel_s5(ax3, std_non_bc, 'Non-BC Spread', STD_CMAP, '% Change SD',
                              vmin=FIXED_STD_VMIN, vmax=FIXED_STD_VMAX, is_std_dev=True, panel_letter=panel_letters[2],
                              lat_coords=lat_non_bc, lon_coords=lon_non_bc)
    mesh4 = plot_map_panel_s5(ax4, std_bc, 'BC Spread', STD_CMAP, '% Change SD',
                              vmin=FIXED_STD_VMIN, vmax=FIXED_STD_VMAX, is_std_dev=True, panel_letter=panel_letters[3],
                              lat_coords=lat_coords_d01, lon_coords=lon_coords_d01)

    # Add Colorbars
    fig.subplots_adjust(left=0.05, right=0.88, top=0.95, bottom=0.08)
    
    # Colorbar for Mean
    cbar_ax_mean = fig.add_axes([0.90, 0.55, 0.02, 0.35])
    if mesh1 or mesh2:
         cb_mean = fig.colorbar(mesh1 if mesh1 else mesh2, cax=cbar_ax_mean, orientation='vertical')
         cb_mean.set_label('Mean Percentage Change (%)', size=CBAR_LABEL_FONTSIZE)
         cb_mean.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)

    # Colorbar for Std Dev
    cbar_ax_std = fig.add_axes([0.90, 0.1, 0.02, 0.35])
    if mesh3 or mesh4:
        cb_std = fig.colorbar(mesh3 if mesh3 else mesh4, cax=cbar_ax_std, orientation='vertical')
        cb_std.set_label('Std. Dev. of Pct. Change (%)', size=CBAR_LABEL_FONTSIZE)
        cb_std.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)

    # Save Figure
    output_path = os.path.join(OUTPUT_DIR, 'figure_s5.png')
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"Error saving Figure S5: {e}")
    plt.close(fig)
    
    # Close datasets
    if 'ds_non_bc' in locals() and ds_non_bc is not None: 
        ds_non_bc.close()
    if 'ds_bc' in locals() and ds_bc is not None: 
        ds_bc.close()

if __name__ == '__main__':
    main() 