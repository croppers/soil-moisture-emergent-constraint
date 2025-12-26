import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import seaborn as sns
import xarray as xr
import os
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import our custom utility functions
from compute_metrics_utils import compute_all_regional_metrics

# Import functions for getting precipitation and evaporation changes
import sys
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change

# Set style
plt.style.use('default')
sns.set_palette("husl")

# Regional bounds and constants
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)
MODEL_TO_EXCLUDE = 'cesm2'
SNOW_METRICS_FILE = 'data/timeseries_data/regional_metrics_snow.csv'
ERA5_WRF_DATA_DIR = 'data/era5_wrf_data'
CMIP6_SNOW_DIR = 'data/snow/cmip6'

# Soil layer depths from figure 4 (in meters)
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

def format_sig_fig(val, sig_figs=2):
    """Format a number to specified significant figures."""
    if val == 0 or np.isnan(val) or np.isinf(val):
        return '0'
    # For scientific notation if very small (< 0.01)
    if abs(val) < 0.01:
        return f'{val:.2e}'
    # For regular numbers, use g format which automatically handles significant figures
    return f'{val:.{sig_figs}g}'

def get_regional_mean_series(data_array, lat_bounds, lon_bounds_180):
    """Calculates regional mean time series from a potentially gridded DataArray."""
    processed_da = data_array.copy()
    lat_coord_names = ['lat', 'latitude', 'nav_lat', 'LATITUDE', 'LAT', 'lat2d']
    lon_coord_names = ['lon', 'longitude', 'nav_lon', 'LONGITUDE', 'LON', 'lon2d']
    actual_lat_coord, actual_lon_coord = None, None
    for lc_name in lat_coord_names: 
        if lc_name in processed_da.coords or lc_name in processed_da.dims: actual_lat_coord = lc_name; break
    for lc_name in lon_coord_names: 
        if lc_name in processed_da.coords or lc_name in processed_da.dims: actual_lon_coord = lc_name; break
    if not actual_lat_coord or not actual_lon_coord:
        return None
    
    # Handle 2D coordinates (common in WRF/ERA5 data)
    if processed_da[actual_lat_coord].ndim == 2 and processed_da[actual_lon_coord].ndim == 2:
        lat_vals = processed_da[actual_lat_coord].values
        lon_vals = processed_da[actual_lon_coord].values
        
        # Convert longitude to -180 to 180 if needed
        if np.any(lon_vals > 180):
            lon_vals = ((lon_vals + 180) % 360) - 180
        
        # Create mask for the region
        mask = (
            (lat_vals >= lat_bounds[0]) &
            (lat_vals <= lat_bounds[1]) &
            (lon_vals >= lon_bounds_180[0]) &
            (lon_vals <= lon_bounds_180[1])
        )
        
        # Apply mask and compute spatial mean
        masked_data = processed_da.where(mask)
        return masked_data.mean(dim=[actual_lat_coord, actual_lon_coord], skipna=True)
    
    # Handle 1D coordinates
    if np.any(processed_da[actual_lon_coord] > 180):
        processed_da = processed_da.assign_coords(
            {actual_lon_coord: (((processed_da[actual_lon_coord] + 180) % 360) - 180)}
        )
    mask = (
        (processed_da[actual_lat_coord] >= lat_bounds[0]) &
        (processed_da[actual_lat_coord] <= lat_bounds[1]) &
        (processed_da[actual_lon_coord] >= lon_bounds_180[0]) &
        (processed_da[actual_lon_coord] <= lon_bounds_180[1])
    )
    selected_region = processed_da.where(mask, drop=False)
    if not selected_region.notnull().any():
        return None
    
    # Determine spatial dimensions to reduce
    spatial_dims_to_reduce = []
    if processed_da[actual_lat_coord].ndim == 1 and actual_lat_coord in processed_da.dims: 
        spatial_dims_to_reduce.append(actual_lat_coord)
    if processed_da[actual_lon_coord].ndim == 1 and actual_lon_coord in processed_da.dims: 
        spatial_dims_to_reduce.append(actual_lon_coord)
    
    if len(spatial_dims_to_reduce) < 2:
        non_time_dims = [d for d in processed_da.dims if 'time' not in d.lower() and d not in ['month', 'bnds', 'lev']]
        if len(non_time_dims) >= 2: 
            spatial_dims_to_reduce = non_time_dims[:2]
        else: 
            return None
    
    try:
        regional_series = selected_region.mean(dim=spatial_dims_to_reduce, skipna=True)
        return regional_series
    except Exception as e_mean: 
        return None

def calculate_cmip6_snow_amplitudes():
    """Calculate snow seasonal amplitudes for CMIP6 models from raw data files."""
    if not os.path.exists(CMIP6_SNOW_DIR):
        return {}
    else:
        cmip6_dir = CMIP6_SNOW_DIR
    
    snow_files = glob.glob(os.path.join(cmip6_dir, '*.nc'))
    
    if not snow_files:
        return {}
    
    # Group files by model
    model_files = {}
    for file_path in snow_files:
        filename = os.path.basename(file_path)
        parts = filename.split('_')
        if len(parts) >= 3:
            model_name = parts[2]
            if model_name not in model_files:
                model_files[model_name] = []
            model_files[model_name].append(file_path)
    
    model_amplitudes = {}
    for model_name, files in model_files.items():
        try:
            datasets = []
            for file_path in sorted(files):
                try:
                    ds = xr.open_dataset(file_path, decode_times=True)
                    if 'snw' in ds.data_vars:
                        datasets.append(ds['snw'])
                    ds.close()
                except Exception as e:
                    continue
            
            if not datasets:
                continue
                
            combined_data = xr.concat(datasets, dim='time')
            regional_mean = get_regional_mean_series(combined_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
            
            if regional_mean is None:
                continue
            
            try:
                time_mask = (regional_mean['time.year'] >= 1980) & (regional_mean['time.year'] <= 2014)
                regional_mean_period = regional_mean.sel(time=time_mask)
            except:
                continue
            
            if regional_mean_period.time.size == 0:
                continue
            
            climatology = regional_mean_period.groupby('time.month').mean(dim='time', skipna=True)
            
            if climatology.isnull().all():
                continue
            
            amplitude = (climatology.max(skipna=True) - climatology.min(skipna=True)).item()
            
            if not np.isnan(amplitude):
                model_amplitudes[model_name] = amplitude
                
        except Exception as e:
            continue
    
    return model_amplitudes

def process_era5_snow_data():
    """Process ERA5 snow data to compute seasonal amplitudes for the 45 km domain."""
    era5_snow_data = []
    
    domain = 'd01'
    snow_file = os.path.join(ERA5_WRF_DATA_DIR, 'era5_snow_monthly.nc')
    dataset_name = 'ERA5 (45km)'

    if not os.path.exists(snow_file):
        return pd.DataFrame()
        
    try:
        with xr.open_dataset(snow_file, decode_times=True) as ds:
            snow_var = None
            potential_vars = ['snow', 'swe', 'snw', 'snow_depth', 'snowc']
            for var in potential_vars:
                if var in ds.data_vars:
                    snow_var = var
                    break
            
            if snow_var is None:
                return pd.DataFrame()
            
            snow_data = ds[snow_var]
            
            # Handle ERA5 2D coordinates specifically
            if 'lat2d' in snow_data.dims and 'lon2d' in snow_data.dims:
                lat_vals = ds['lat'].values
                lon_vals = ds['lon'].values
                
                if np.any(lon_vals > 180):
                    lon_vals = ((lon_vals + 180) % 360) - 180
                
                mask = (
                    (lat_vals >= REGION_LAT_BOUNDS[0]) &
                    (lat_vals <= REGION_LAT_BOUNDS[1]) &
                    (lon_vals >= REGION_LON_BOUNDS_180[0]) &
                    (lon_vals <= REGION_LON_BOUNDS_180[1])
                )
                
                masked_data = snow_data.where(mask)
                regional_ts = masked_data.mean(dim=['lat2d', 'lon2d'], skipna=True)
                
            else:
                regional_ts = get_regional_mean_series(snow_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
            
            if regional_ts is not None and 'time' in regional_ts.dims:
                clim = regional_ts.groupby('time.month').mean(dim='time', skipna=True)
                if clim.month.size == 12 and not clim.isnull().all():
                    amplitude = float((clim.max(dim='month', skipna=True) - clim.min(dim='month', skipna=True)).item())
                    
                    era5_snow_data.append({
                        'model': 'era5',
                        'snow_amplitude': amplitude,
                        'dataset': dataset_name
                    })
            
    except Exception:
        return pd.DataFrame()

    return pd.DataFrame(era5_snow_data)

def get_snow_vs_sm_data():
    """Get combined snow and soil moisture data for panel (a)."""
    print("Preparing snow vs soil moisture data...")
    
    # Get soil moisture data
    sm_data = compute_all_regional_metrics('data')
    if sm_data.empty:
        return pd.DataFrame()
    
    sm_data_cleaned = sm_data.dropna(subset=['hist_amplitude', 'pct_change', 'ensemble']).copy()
    if sm_data_cleaned.empty:
        return pd.DataFrame()

    # Exclude CESM2
    sm_data_cleaned = sm_data_cleaned[sm_data_cleaned['model'].str.lower() != MODEL_TO_EXCLUDE.lower()]

    # Get snow data from different sources
    df_snow_wus = pd.DataFrame()
    try:
        df_snow_raw = pd.read_csv(SNOW_METRICS_FILE)
        df_snow_wus = df_snow_raw[df_snow_raw['domain'] == 'd01'][['model', 'hist_amplitude_swe']].copy()
        df_snow_wus.rename(columns={'hist_amplitude_swe': 'snow_amplitude'}, inplace=True)
        df_snow_wus['dataset'] = 'WUS-D3 (45km)'
    except FileNotFoundError:
        pass
    
    df_snow_era5 = process_era5_snow_data()
    
    cmip6_snow_amplitudes = calculate_cmip6_snow_amplitudes()
    df_snow_cmip6 = pd.DataFrame()
    if cmip6_snow_amplitudes:
        cmip6_data_list = []
        for model_name, amplitude in cmip6_snow_amplitudes.items():
            cmip6_data_list.append({
                'model': model_name,
                'snow_amplitude': amplitude,
                'dataset': 'CMIP6'
            })
        df_snow_cmip6 = pd.DataFrame(cmip6_data_list)
    
    # Combine all snow data
    all_snow_data = []
    if not df_snow_wus.empty:
        all_snow_data.append(df_snow_wus[['model', 'snow_amplitude', 'dataset']])
    if not df_snow_era5.empty:
        all_snow_data.append(df_snow_era5[['model', 'snow_amplitude', 'dataset']])
    if not df_snow_cmip6.empty:
        all_snow_data.append(df_snow_cmip6[['model', 'snow_amplitude', 'dataset']])
    
    if not all_snow_data:
        return pd.DataFrame()
    
    df_snow_combined = pd.concat(all_snow_data, ignore_index=True)
    
    # Merge snow and soil moisture data
    merged_data = []
    
    for _, snow_row in df_snow_combined.iterrows():
        model_name = snow_row['model']
        snow_amp = snow_row['snow_amplitude']
        dataset = snow_row['dataset']
        
        # Find matching soil moisture data
        if dataset == 'WUS-D3 (45km)':
            ensemble_name = 'wus_d01'
            sm_match = sm_data_cleaned[(sm_data_cleaned['model'] == model_name) & (sm_data_cleaned['ensemble'] == ensemble_name)]
        elif dataset == 'ERA5 (45km)':
            ensemble_name = 'era5_d01'
            sm_match = sm_data_cleaned[(sm_data_cleaned['model'] == 'era5') & (sm_data_cleaned['ensemble'] == ensemble_name)]
        elif dataset == 'CMIP6':
            sm_match = sm_data_cleaned[(sm_data_cleaned['model'].str.upper() == model_name.upper()) & (sm_data_cleaned['ensemble'] == 'cmip6')]
        else:
            continue
        
        if not sm_match.empty:
            sm_pct_change = sm_match['pct_change'].iloc[0]
            merged_data.append({
                'model': model_name,
                'dataset': dataset,
                'snow_amplitude': snow_amp,
                'sm_pct_change': sm_pct_change
            })
    
    return pd.DataFrame(merged_data)

def compute_precipitation_change_from_files():
    """Compute annual precipitation change directly from NetCDF files for all available models."""
    from pathlib import Path
    
    CMIP6_DATA_DIR = 'data/model_data/pr'
    REGION_LAT_BOUNDS = (32, 45)
    REGION_LON_BOUNDS_180 = (-115, -100)
    HIST_PERIOD = ('1980-01-01', '2014-12-31')
    FUT_PERIOD = ('2070-01-01', '2099-12-31')
    
    def get_regional_mean_series(data_array, lat_bounds, lon_bounds_180):
        """Calculate regional mean time series from a DataArray."""
        processed_da = data_array.copy()
        
        lat_coord_names = ['lat', 'latitude', 'nav_lat', 'LATITUDE', 'LAT', 'lat2d']
        lon_coord_names = ['lon', 'longitude', 'nav_lon', 'LONGITUDE', 'LON', 'lon2d']
        
        actual_lat_coord, actual_lon_coord = None, None
        for lc_name in lat_coord_names:
            if lc_name in processed_da.coords or lc_name in processed_da.dims:
                actual_lat_coord = lc_name
                break
        for lc_name in lon_coord_names:
            if lc_name in processed_da.coords or lc_name in processed_da.dims:
                actual_lon_coord = lc_name
                break
        
        if not actual_lat_coord or not actual_lon_coord:
            return None
        
        if processed_da[actual_lat_coord].ndim == 2 and processed_da[actual_lon_coord].ndim == 2:
            lat_vals = processed_da[actual_lat_coord].values
            lon_vals = processed_da[actual_lon_coord].values
            
            if np.any(lon_vals > 180):
                lon_vals = ((lon_vals + 180) % 360) - 180
            
            mask = (
                (lat_vals >= lat_bounds[0]) &
                (lat_vals <= lat_bounds[1]) &
                (lon_vals >= lon_bounds_180[0]) &
                (lon_vals <= lon_bounds_180[1])
            )
            
            masked_data = processed_da.where(mask)
            return masked_data.mean(dim=[actual_lat_coord, actual_lon_coord], skipna=True)
        
        if np.any(processed_da[actual_lon_coord] > 180):
            processed_da = processed_da.assign_coords(
                {actual_lon_coord: (((processed_da[actual_lon_coord] + 180) % 360) - 180)}
            )
        
        mask = (
            (processed_da[actual_lat_coord] >= lat_bounds[0]) &
            (processed_da[actual_lat_coord] <= lat_bounds[1]) &
            (processed_da[actual_lon_coord] >= lon_bounds_180[0]) &
            (processed_da[actual_lon_coord] <= lon_bounds_180[1])
        )
        
        selected_region = processed_da.where(mask, drop=False)
        if not selected_region.notnull().any():
            return None
        
        spatial_dims_to_reduce = []
        if processed_da[actual_lat_coord].ndim == 1 and actual_lat_coord in processed_da.dims:
            spatial_dims_to_reduce.append(actual_lat_coord)
        if processed_da[actual_lon_coord].ndim == 1 and actual_lon_coord in processed_da.dims:
            spatial_dims_to_reduce.append(actual_lon_coord)
        
        if len(spatial_dims_to_reduce) < 2:
            non_time_dims = [d for d in processed_da.dims if 'time' not in d.lower() and d not in ['month', 'bnds', 'lev']]
            if len(non_time_dims) >= 2:
                spatial_dims_to_reduce = non_time_dims[:2]
            else:
                return None
        
        try:
            regional_series = selected_region.mean(dim=spatial_dims_to_reduce, skipna=True)
            return regional_series
        except Exception:
            return None
    
    model_path = Path(CMIP6_DATA_DIR)
    pr_files = (list(model_path.glob('pr_Amon_*_historical*.nc')) + 
                list(model_path.glob('*/pr_Amon_*_historical*.nc')))
    model_names = set()
    for f in pr_files:
        parts = f.name.split('_')
        if len(parts) >= 3:
            model_name = parts[2]
            model_names.add(model_name)
    
    precip_data = []
    
    for model_name in sorted(model_names):
        hist_files = sorted(list(model_path.glob(f'pr_Amon_{model_name}_historical*.nc')) + 
                           list(model_path.glob(f'{model_name}/pr_Amon_{model_name}_historical*.nc')))
        fut_files = sorted(list(model_path.glob(f'pr_Amon_{model_name}_ssp370*.nc')) + 
                          list(model_path.glob(f'{model_name}/pr_Amon_{model_name}_ssp370*.nc')))
        
        if not hist_files or not fut_files:
            continue
        
        try:
            # Load historical
            hist_datasets = []
            for f in hist_files:
                try:
                    ds = xr.open_dataset(f, decode_times=True)
                    if 'pr' in ds.data_vars:
                        hist_datasets.append(ds['pr'])
                    ds.close()
                except:
                    continue
            
            if not hist_datasets:
                continue
            
            hist_data = xr.concat(hist_datasets, dim='time').sortby('time')
            hist_data = hist_data.sel(time=(hist_data['time.year'] >= 1980) & 
                                      (hist_data['time.year'] <= 2014))
            
            # Load future
            fut_datasets = []
            for f in fut_files:
                try:
                    ds = xr.open_dataset(f, decode_times=True)
                    if 'pr' in ds.data_vars:
                        fut_datasets.append(ds['pr'])
                    ds.close()
                except:
                    continue
            
            if not fut_datasets:
                continue
            
            fut_data = xr.concat(fut_datasets, dim='time').sortby('time')
            fut_data = fut_data.sel(time=(fut_data['time.year'] >= 2070) & 
                                   (fut_data['time.year'] <= 2099))
            
            # Calculate regional means
            hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
            fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
            
            if hist_regional is None or fut_regional is None:
                continue
            
            # Calculate annual means
            hist_mean = float(hist_regional.mean(dim='time', skipna=True).item())
            fut_mean = float(fut_regional.mean(dim='time', skipna=True).item())
            
            # Convert from kg/m²/s to mm/day (1 kg/m²/s = 86400 mm/day)
            # Check if conversion is needed (values < 0.01 are likely in kg/m²/s)
            if hist_mean < 0.01 and fut_mean < 0.01:
                hist_mean_mmday = hist_mean * 86400
                fut_mean_mmday = fut_mean * 86400
            else:
                hist_mean_mmday = hist_mean
                fut_mean_mmday = fut_mean
            
            pr_change = fut_mean_mmday - hist_mean_mmday
            precip_data.append({
                'model': model_name,
                'PR_Change_mm_day': pr_change,
                'hist_precip_mmday': hist_mean_mmday,
                'fut_precip_mmday': fut_mean_mmday
            })
        except Exception as e:
            continue
    
    return pd.DataFrame(precip_data)

def get_p_e_vs_sm_data():
    """Get P-E (precipitation minus evaporation) vs SM change data for panel (b)."""
    print("Preparing P-E vs soil moisture data...")
    
    try:
        # Load SM change from timeseries
        sm_data = {}
        try:
            import xarray as xr
            hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
            fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
            
            with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
                with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                    if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                        hist_models = set(str(m).upper() for m in ds_hist.model.values)
                        fut_models = set(str(m).upper() for m in ds_fut.model.values)
                        common_models = hist_models & fut_models
                        
                        for model_name in common_models:
                            try:
                                hist_model_name = [m for m in ds_hist.model.values if str(m).upper() == model_name][0]
                                fut_model_name = [m for m in ds_fut.model.values if str(m).upper() == model_name][0]
                                
                                hist_ts = ds_hist['regional_mean_sm'].sel(model=hist_model_name)
                                fut_ts = ds_fut['regional_mean_sm'].sel(model=fut_model_name)
                                
                                hist_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & 
                                                       (hist_ts['time.year'] <= 2014))
                                fut_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & 
                                                     (fut_ts['time.year'] <= 2099))
                                
                                if hist_data.time.size > 0 and fut_data.time.size > 0:
                                    hist_mean = float(hist_data.mean(dim='time', skipna=True).item())
                                    fut_mean = float(fut_data.mean(dim='time', skipna=True).item())
                                    
                                    if not np.isnan(hist_mean) and not np.isnan(fut_mean) and hist_mean != 0:
                                        pct_change = ((fut_mean - hist_mean) / hist_mean) * 100.0
                                        if not np.isnan(pct_change):
                                            sm_data[model_name] = pct_change
                            except:
                                continue
        except Exception as e:
            print(f"  Warning: Could not load SM data from timeseries: {e}")
        
        # Get precipitation and evaporation changes for each model
        p_e_data = []
        for model_name in sorted(sm_data.keys()):
            # Get precipitation change
            pr_changes = get_seasonal_precipitation_change(model_name)
            pr_annual = pr_changes.get('Annual') if pr_changes else None
            
            # Get evaporation change
            evap_changes = get_seasonal_evaporation_change(model_name)
            evap_annual = evap_changes.get('Annual') if evap_changes else None
            
            # Calculate P-E
            if pr_annual is not None and evap_annual is not None:
                p_e_change = pr_annual - evap_annual
                sm_change = sm_data[model_name]
                
                p_e_data.append({
                    'model': model_name,
                    'dataset': 'CMIP6',
                    'P_E_Change_mm_day': p_e_change,
                    'SM_Change_percent': sm_change
                })
        
        df = pd.DataFrame(p_e_data)
        
        print(f"  Loaded P-E vs soil moisture data:")
        print(f"    CMIP6: {len(df)} models")
        
        return df
        
    except Exception as e:
        print(f"  Error loading P-E data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def get_residuals_data():
    """Get residuals of SM change after regressing out soil depth, vs precipitation change."""
    print("Preparing residuals data (SM change residuals vs precipitation change)...")
    
    try:
        # Compute precipitation trends from files (includes all 23 models)
        precip_df = compute_precipitation_change_from_files()
        
        if precip_df.empty:
            print(f"  Warning: No precipitation data computed from files")
            return pd.DataFrame()
        
        precip_df = precip_df.dropna(subset=['PR_Change_mm_day', 'model'])
        
        # Add CanESM5-1 if CanESM5 exists
        if 'CanESM5' in precip_df['model'].values:
            canesm5_data = precip_df[precip_df['model'] == 'CanESM5'].iloc[0].copy()
            canesm5_data['model'] = 'CanESM5-1'
            precip_df = pd.concat([precip_df, canesm5_data.to_frame().T], ignore_index=True)
        
        # Add KACE-1-0-G from original CSV if missing
        if 'KACE-1-0-G' not in precip_df['model'].str.upper().values:
            # Check only local CSV file
            possible_paths = [
                original_csv,  # duplicate/data/all_datasets_precipitation_vs_soil_moisture_comparison.csv
            ]
            
            original_df = None
            for csv_path in possible_paths:
                if os.path.exists(csv_path):
                    try:
                        original_df = pd.read_csv(csv_path)
                        break
                    except:
                        continue
            
            if original_df is not None:
                kace_data = original_df[(original_df['dataset'] == 'CMIP6') & 
                                       (original_df['model'].str.upper() == 'KACE-1-0-G')]
                if not kace_data.empty:
                    kace_row = kace_data.iloc[0]
                    new_row = pd.DataFrame({
                        'model': [kace_row['model']],
                        'hist_precip_mmday': [np.nan],
                        'fut_precip_mmday': [np.nan],
                        'precip_change_pct': [np.nan],
                        'PR_Change_mm_day': [kace_row['PR_Change_mm_day']]
                    })
                    precip_df = pd.concat([precip_df, new_row], ignore_index=True)
        
        # Load SM change from timeseries
        sm_data = {}
        try:
            import xarray as xr
            hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
            fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
            
            with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
                with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                    if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                        hist_models = set(str(m).upper() for m in ds_hist.model.values)
                        fut_models = set(str(m).upper() for m in ds_fut.model.values)
                        common_models = hist_models & fut_models
                        
                        for model_name in common_models:
                            try:
                                hist_model_name = [m for m in ds_hist.model.values if str(m).upper() == model_name][0]
                                fut_model_name = [m for m in ds_fut.model.values if str(m).upper() == model_name][0]
                                
                                hist_ts = ds_hist['regional_mean_sm'].sel(model=hist_model_name)
                                fut_ts = ds_fut['regional_mean_sm'].sel(model=fut_model_name)
                                
                                hist_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & 
                                                       (hist_ts['time.year'] <= 2014))
                                fut_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & 
                                                     (fut_ts['time.year'] <= 2099))
                                
                                if hist_data.time.size > 0 and fut_data.time.size > 0:
                                    hist_mean = float(hist_data.mean(dim='time', skipna=True).item())
                                    fut_mean = float(fut_data.mean(dim='time', skipna=True).item())
                                    
                                    if not np.isnan(hist_mean) and not np.isnan(fut_mean) and hist_mean != 0:
                                        pct_change = ((fut_mean - hist_mean) / hist_mean) * 100.0
                                        if not np.isnan(pct_change):
                                            sm_data[model_name] = pct_change
                            except:
                                continue
        except Exception as e:
            print(f"  Warning: Could not load SM data from timeseries: {e}")
        
        # Prepare soil depth data
        soil_depth_df = pd.DataFrame([
            {'model': model, 'soil_depth_m': depth} 
            for model, depth in SOIL_DEPTHS_CMIP6.items()
        ])
        
        # Combine all data for CMIP6
        combined_data = []
        for _, row in precip_df.iterrows():
            model_name = str(row['model']).upper()
            pr_change = row['PR_Change_mm_day']
            sm_change = sm_data.get(model_name)
            
            # Get soil depth
            soil_depth_match = soil_depth_df[soil_depth_df['model'].str.upper() == model_name]
            soil_depth = None
            if not soil_depth_match.empty:
                soil_depth = soil_depth_match['soil_depth_m'].iloc[0]
            
            # Only include if we have all three variables
            if sm_change is not None and soil_depth is not None and not pd.isna(pr_change):
                combined_data.append({
                    'model': row['model'],
                    'precip_change': pr_change,
                    'soil_depth': soil_depth,
                    'sm_change': sm_change
                })
        
        df = pd.DataFrame(combined_data)
        
        if len(df) < 2:
            print(f"  Warning: Not enough data points ({len(df)}) for residual analysis")
            return pd.DataFrame()
        
        # Fit SM_change ~ soil_depth
        from sklearn.linear_model import LinearRegression
        X_depth = df['soil_depth'].values.reshape(-1, 1)
        y_sm = df['sm_change'].values
        
        depth_model = LinearRegression()
        depth_model.fit(X_depth, y_sm)
        
        # Compute predicted values and residuals
        y_pred = depth_model.predict(X_depth)
        residuals = y_sm - y_pred
        
        # Add residuals to dataframe
        df['residuals'] = residuals
        
        print(f"  Computed residuals for {len(df)} CMIP6 models")
        print(f"    Residual range: {residuals.min():.2f} to {residuals.max():.2f} %")
        
        return df
        
    except Exception as e:
        print(f"  Error preparing residuals data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def get_precip_vs_sm_data():
    """Get precipitation vs soil moisture data for panel (a) - computing from files for all models."""
    print("Preparing precipitation vs soil moisture data...")
    
    try:
        # Compute precipitation trends from files (includes all 23 models)
        precip_df = compute_precipitation_change_from_files()
        
        if precip_df.empty:
            print(f"  Warning: No precipitation data computed from files")
            return pd.DataFrame()
        
        precip_df = precip_df.dropna(subset=['PR_Change_mm_day', 'model'])
        
        # Add CanESM5-1 if CanESM5 exists (CanESM5-1 uses same precipitation data as CanESM5)
        if 'CanESM5' in precip_df['model'].values:
            canesm5_data = precip_df[precip_df['model'] == 'CanESM5'].iloc[0].copy()
            canesm5_data['model'] = 'CanESM5-1'
            precip_df = pd.concat([precip_df, canesm5_data.to_frame().T], ignore_index=True)
        
        # Load SM change from timeseries (same as predictor comparison)
        sm_data = {}
        try:
            import xarray as xr
            hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
            fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
            
            with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
                with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                    if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                        hist_models = set(str(m).upper() for m in ds_hist.model.values)
                        fut_models = set(str(m).upper() for m in ds_fut.model.values)
                        common_models = hist_models & fut_models
                        
                        for model_name in common_models:
                            try:
                                hist_model_name = [m for m in ds_hist.model.values if str(m).upper() == model_name][0]
                                fut_model_name = [m for m in ds_fut.model.values if str(m).upper() == model_name][0]
                                
                                hist_ts = ds_hist['regional_mean_sm'].sel(model=hist_model_name)
                                fut_ts = ds_fut['regional_mean_sm'].sel(model=fut_model_name)
                                
                                hist_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & 
                                                       (hist_ts['time.year'] <= 2014))
                                fut_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & 
                                                     (fut_ts['time.year'] <= 2099))
                                
                                if hist_data.time.size > 0 and fut_data.time.size > 0:
                                    hist_mean = float(hist_data.mean(dim='time', skipna=True).item())
                                    fut_mean = float(fut_data.mean(dim='time', skipna=True).item())
                                    
                                    if not np.isnan(hist_mean) and not np.isnan(fut_mean) and hist_mean != 0:
                                        pct_change = ((fut_mean - hist_mean) / hist_mean) * 100.0
                                        if not np.isnan(pct_change):
                                            sm_data[model_name] = pct_change
                            except:
                                continue
        except Exception as e:
            print(f"  Warning: Could not load SM data from timeseries: {e}")
        
        # Merge precipitation and SM data for CMIP6
        cmip6_data = []
        for _, row in precip_df.iterrows():
            model_name = str(row['model']).upper()
            pr_change = row['PR_Change_mm_day']
            sm_change = sm_data.get(model_name)
            if sm_change is not None and not pd.isna(pr_change):
                cmip6_data.append({
                    'model': row['model'],
                    'dataset': 'CMIP6',
                    'PR_Change_mm_day': pr_change,
                    'SM_Change_percent': sm_change
                })
        
        df_cmip6 = pd.DataFrame(cmip6_data)
        
        # Compute WUS-D3 data from CSV and soil moisture metrics
        wus_data = []
        try:
            # Load WUS-D3 precipitation data from CSV
            pr_data_file = 'data/pr_data.csv'
            if os.path.exists(pr_data_file):
                pr_df = pd.read_csv(pr_data_file)
                
                # Get soil moisture data using compute_all_regional_metrics
                sm_data_all = compute_all_regional_metrics('data')
                sm_wus = sm_data_all[(sm_data_all['ensemble'] == 'wus_d01') & 
                                     sm_data_all['pct_change'].notna()].copy()
                
                # Merge precipitation and SM data for WUS-D3 d01
                for _, pr_row in pr_df.iterrows():
                    model_name = str(pr_row['models']).strip()
                    pr_change = pr_row['precipitation_trends_d01']
                    
                    if pd.isna(pr_change):
                        continue
                    
                    # Find matching SM change (case-insensitive)
                    sm_match = sm_wus[sm_wus['model'].str.strip().str.upper() == model_name.upper()]
                    if not sm_match.empty:
                        sm_change = sm_match['pct_change'].iloc[0]
                        
                        wus_data.append({
                            'model': model_name,
                            'dataset': 'WUS-D3 (45km)',
                            'PR_Change_mm_day': pr_change,
                            'SM_Change_percent': sm_change
                        })
        except Exception as e:
            print(f"  Warning: Could not compute WUS-D3 data: {e}")
            import traceback
            traceback.print_exc()
        
        # Combine CMIP6 and WUS-D3
        if wus_data:
            df_wus = pd.DataFrame(wus_data)
            df = pd.concat([df_cmip6, df_wus], ignore_index=True)
        else:
            df = df_cmip6
        
        print(f"  Loaded precipitation vs soil moisture data:")
        for dataset in sorted(df['dataset'].unique()):
            count = len(df[df['dataset'] == dataset])
            print(f"    {dataset}: {count} models")
        
        return df
        
    except Exception as e:
        print(f"  Error loading precipitation data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def fit_mlr_soil_depth_p_e(df):
    """Fit MLR model with soil depth + P-E to predict SM change."""
    if df.empty or len(df) < 3:
        return None
    
    X_depth = df['soil_depth'].values.reshape(-1, 1)
    X_p_e = df['p_e_change'].values.reshape(-1, 1)
    X_both = df[['soil_depth', 'p_e_change']].values
    y = df['sm_change'].values
    
    # Model: Soil depth + P-E
    model = LinearRegression()
    model.fit(X_both, y)
    y_pred = model.predict(X_both)
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    # Calculate adjusted R²
    n = len(y)
    k = 2  # Two predictors
    
    # Adjusted R² = 1 - (1 - R²) * (n - 1) / (n - k - 1)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1) if (n - k - 1) > 0 else r2
    
    results = {
        'y_pred': y_pred,
        'r2': r2,
        'adj_r2': adj_r2,
        'rmse': rmse,
        'y_true': y,
        'coefficients': {
            'soil_depth': model.coef_[0],
            'p_e': model.coef_[1],
            'intercept': model.intercept_
        }
    }
    
    return results

def main():
    print("Creating new Figure 5 with precipitation and residuals panels...")
    
    # Get data for all panels
    precip_data = get_precip_vs_sm_data()
    p_e_data = get_p_e_vs_sm_data()
    residuals_data = get_residuals_data()
    
    if precip_data.empty and p_e_data.empty and residuals_data.empty:
        print("Error: No data available for any panel")
        return
    
    # Define colors and markers (matching Figure 3 style)
    colors = {
        'CMIP6': (204/255, 121/255, 167/255),  # Pink
        'WUS-D3 (45km)': (0/255, 158/255, 115/255),  # Green
        'ERA5 (45km)': (86/255, 180/255, 233/255)   # Blue
    }
    
    markers = {
        'CMIP6': 'o',  # Circle
        'WUS-D3 (45km)': 's',  # Square
        'ERA5 (45km)': '^'   # Triangle
    }
    
    # Styling constants - manuscript-ready with thicker lines, stronger colors, larger fonts relative to figure size
    PANEL_LETTER_FONTSIZE = 16  # Increased from 14
    AXIS_LABEL_FONTSIZE = 13  # Increased from 11
    TICK_LABEL_FONTSIZE = 11  # Increased from 9
    LEGEND_FONTSIZE = 10  # Increased from 9
    REGRESSION_TEXT_FONTSIZE = 10  # Increased from 9
    
    # Create figure with 1x3 layout for three panels with shared y-axis
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    plt.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.12, wspace=0.25)
    
    # Add panel labels (matching Figure 4 style)
    panel_kwargs = dict(fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', ha='left', color='black',
                        bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
    ax1.text(0.02, 0.98, '(a)', transform=ax1.transAxes, **panel_kwargs)
    ax2.text(0.02, 0.98, '(b)', transform=ax2.transAxes, **panel_kwargs)
    ax3.text(0.02, 0.98, '(c)', transform=ax3.transAxes, **panel_kwargs)
    
    # PANEL A: Precipitation vs Soil Moisture Change (using predictor comparison style)
    if not precip_data.empty:
        print("Creating Panel A: Precipitation vs Soil Moisture")
        
        custom_legend_handles_a = []
        custom_legend_labels_a = []
        
        datasets = sorted(precip_data['dataset'].unique())
        
        for dataset in datasets:
            data_subset = precip_data[precip_data['dataset'] == dataset]
            color = colors.get(dataset, 'gray')
            marker = markers.get(dataset, 'o')
            
            # Use larger, more visible markers with thicker edges and stronger colors for manuscript
            ax1.scatter(data_subset['PR_Change_mm_day'], data_subset['SM_Change_percent'],
                      c=[color], s=100, alpha=0.85, marker=marker, 
                      edgecolors='black', linewidth=1.5, zorder=3)
            
                # Calculate correlation if enough points
            if len(data_subset) >= 2:
                x_vals = data_subset['PR_Change_mm_day'].values
                y_vals = data_subset['SM_Change_percent'].values
                slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
                
                # Sort for smooth line plotting (matching predictor comparison style)
                sort_idx = np.argsort(x_vals)
                x_vals_sorted = x_vals[sort_idx]
                y_vals_sorted = y_vals[sort_idx]
                
                # Plot trend line with thicker linewidth for manuscript
                x_trend = np.linspace(x_vals.min(), x_vals.max(), 100)
                y_trend = slope * x_trend + intercept
                ax1.plot(x_trend, y_trend, color=color, linestyle='--', linewidth=2.5, alpha=0.9, zorder=2)
                
                # Create legend entry
                # Format to 2 significant figures
                r_val_str = format_sig_fig(r_val)
                p_val_str = format_sig_fig(p_val)
                legend_label = f"{dataset} (R={r_val_str}, p={p_val_str})"
                legend_handle = Line2D([0], [0], color=color, marker=marker, 
                                      linestyle='--', markersize=9, markerfacecolor=color,
                                      linewidth=2.5, alpha=0.9, markeredgewidth=1.5)  # Thicker for manuscript
            else:
                legend_label = f"{dataset} (n={len(data_subset)})"
                legend_handle = Line2D([0], [0], color=color, marker=marker, 
                                      linestyle='None', markersize=9, markerfacecolor=color, 
                                      alpha=0.85, markeredgewidth=1.5)
            
            custom_legend_handles_a.append(legend_handle)
            custom_legend_labels_a.append(legend_label)
        
        ax1.set_xlabel('Precipitation Change (mm/day)', fontsize=AXIS_LABEL_FONTSIZE)
        ax1.set_ylabel('Soil Moisture Change (%)', fontsize=AXIS_LABEL_FONTSIZE)
        # Y-axis label only on leftmost panel when sharing y-axis
        ax1.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE)
        # No grid lines (consistent with Figures 1-4)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        # No zero reference lines (consistent with Figures 1-4)
        ax1.legend(custom_legend_handles_a, custom_legend_labels_a, loc='best', fontsize=LEGEND_FONTSIZE, frameon=False)
    
    # PANEL B: P-E Change vs SM Change
    if not p_e_data.empty:
        print("Creating Panel B: P-E Change vs Soil Moisture Change")
        
        cmip6_subset = p_e_data[p_e_data['dataset'] == 'CMIP6']
        
        if len(cmip6_subset) >= 2:
            x_vals = cmip6_subset['P_E_Change_mm_day'].values
            y_vals = cmip6_subset['SM_Change_percent'].values
            
            # Plot data
            cmip6_color = colors.get('CMIP6', (204/255, 121/255, 167/255))
            ax2.scatter(x_vals, y_vals, s=100, alpha=0.85, color=cmip6_color, 
                       marker='o', edgecolors='black', linewidth=1.5, zorder=3)
        
            # Calculate correlation
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            
            # Plot trend line
            x_trend = np.linspace(x_vals.min(), x_vals.max(), 100)
            y_trend = slope * x_trend + intercept
            ax2.plot(x_trend, y_trend, color=cmip6_color, linestyle='--', linewidth=2.5, alpha=0.9, zorder=2)
            
            # Create legend entry - position in bottom left to match panel (a)
            # Format to 2 significant figures
            r_val_str = format_sig_fig(r_val)
            p_val_str = format_sig_fig(p_val)
            legend_label = f"CMIP6\nR={r_val_str}, p={p_val_str}"
            legend_handle = Line2D([0], [0], color=cmip6_color, marker='o', 
                                  linestyle='--', markersize=9, markerfacecolor=cmip6_color,
                                    linewidth=2.5, alpha=0.9, markeredgewidth=1.5)
            ax2.legend([legend_handle], [legend_label], loc='best',
                        fontsize=LEGEND_FONTSIZE, frameon=False)
        
        ax2.set_xlabel('P-E Change (mm/day)', fontsize=AXIS_LABEL_FONTSIZE)
        # Y-axis label removed - shared with panel (a)
        ax2.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE)
        # No grid lines (consistent with Figures 1-4)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        # No zero reference lines (consistent with Figures 1-4)
        
        print(f"  Panel B: {len(cmip6_subset)} CMIP6 models")
        print(f"    P-E vs SM correlation: R={r_val:.3f}, p={p_val:.4f}")
    
    # PANEL C: MLR Predicted vs Observed SM Change (Soil Depth + P-E)
    mlr_results = None
    if not p_e_data.empty:
        print("Creating Panel C: MLR Predicted vs Observed (Soil Depth + P-E)")
        
        # Prepare data for MLR: need soil depth, P-E, and SM change
        mlr_data = []
        cmip6_subset = p_e_data[p_e_data['dataset'] == 'CMIP6']
        
        # Prepare soil depth data
        soil_depth_df = pd.DataFrame([
            {'model': model, 'soil_depth_m': depth} 
            for model, depth in SOIL_DEPTHS_CMIP6.items()
        ])
        
        for _, row in cmip6_subset.iterrows():
            model_name = str(row['model']).upper()
            p_e_change = row['P_E_Change_mm_day']
            sm_change = row['SM_Change_percent']
            
            # Get soil depth
            soil_depth_match = soil_depth_df[soil_depth_df['model'].str.upper() == model_name]
            if not soil_depth_match.empty:
                soil_depth = soil_depth_match['soil_depth_m'].iloc[0]
                mlr_data.append({
                    'model': row['model'],
                    'soil_depth': soil_depth,
                    'p_e_change': p_e_change,
                    'sm_change': sm_change
                })
        
        mlr_df = pd.DataFrame(mlr_data)
        
        if len(mlr_df) >= 3:
            mlr_results = fit_mlr_soil_depth_p_e(mlr_df)
            
            if mlr_results:
                y_true = mlr_results['y_true']
                y_pred = mlr_results['y_pred']
                r2 = mlr_results['r2']
                rmse = mlr_results['rmse']
                adj_r2 = mlr_results['adj_r2']
            
                cmip6_color = colors.get('CMIP6', (204/255, 121/255, 167/255))
                # Flip axes: predicted on x, observed on y
                ax3.scatter(y_pred, y_true, alpha=0.85, s=100, color=cmip6_color, marker='o', edgecolors='black', linewidth=1.5, zorder=3)
            
                # Calculate correlation between predicted and observed
                r_val, p_val = stats.pearsonr(y_true, y_pred)
                
                # Add 1:1 line with thicker linewidth for manuscript (flipped axes)
                min_val = min(y_true.min(), y_pred.min())
                max_val = max(y_true.max(), y_pred.max())
                ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2.5, 
                        alpha=0.9, zorder=2, label='1:1 line')
            
                ax3.set_xlabel('Predicted SM Change (%)\n(Top Soil Layer Depth + P-E Change)', fontsize=AXIS_LABEL_FONTSIZE)
                # Y-axis label removed - shared with panel (a)
                ax3.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE)
                
                # Create legend entry - position in lower left to match panel (a), style like panel (b)
                # Format to 2 significant figures
                r_val_str = format_sig_fig(r_val)
                p_val_str = format_sig_fig(p_val)
                legend_label = f"CMIP6\nR={r_val_str}, p={p_val_str}"
            legend_handle = Line2D([0], [0], color=cmip6_color, marker='o', 
                                  linestyle='--', markersize=9, markerfacecolor=cmip6_color,
                                  linewidth=2.5, alpha=0.9, markeredgewidth=1.5)
            ax3.legend([legend_handle], [legend_label], fontsize=LEGEND_FONTSIZE, 
                          frameon=False, loc='lower left')
                
            # No grid lines (consistent with Figures 1-4)
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)
            # No zero reference lines (consistent with Figures 1-4)
            
        print(f"  Panel C: {len(mlr_df)} CMIP6 models")
        print(f"    R² = {r2:.3f}, adj R² = {adj_r2:.3f}, RMSE = {rmse:.2f}%")
        print(f"    Correlation: R = {r_val:.3f}, p = {p_val:.4f}")
        print(f"    Coefficients: Soil Depth = {mlr_results['coefficients']['soil_depth']:.2f} %/m, P-E = {mlr_results['coefficients']['p_e']:.2f} %/(mm/day)")
    
    # Set shared y-axis limits and ticks across all panels
    all_y_values = []
    
    # Collect y-values from panel (a)
    if not precip_data.empty:
        all_y_values.extend(precip_data['SM_Change_percent'].dropna().tolist())
    
    # Collect y-values from panel (b)
    if not p_e_data.empty:
        cmip6_subset = p_e_data[p_e_data['dataset'] == 'CMIP6']
        if len(cmip6_subset) >= 2:
            all_y_values.extend(cmip6_subset['SM_Change_percent'].dropna().tolist())
    
    # Collect y-values from panel (c) - both observed and predicted
    if mlr_results:
        all_y_values.extend(mlr_results['y_true'].tolist())
        all_y_values.extend(mlr_results['y_pred'].tolist())
    
    if all_y_values:
        y_min = np.min(all_y_values)
        y_max = np.max(all_y_values)
        # Add some padding
        y_range = y_max - y_min
        y_padding = y_range * 0.05
        y_lim_min = y_min - y_padding
        y_lim_max = y_max + y_padding
        
        # Set same y-axis limits for all panels
        ax1.set_ylim(y_lim_min, y_lim_max)
        ax2.set_ylim(y_lim_min, y_lim_max)
        ax3.set_ylim(y_lim_min, y_lim_max)
        
        # Set same y-axis ticks for all panels
        # Use reasonable tick spacing
        y_ticks = np.linspace(y_lim_min, y_lim_max, 6)
        ax1.set_yticks(y_ticks)
        ax2.set_yticks(y_ticks)
        ax3.set_yticks(y_ticks)
        
        # Only show y-axis labels on the leftmost panel (ax1)
        ax1.tick_params(axis='y', which='major', labelsize=TICK_LABEL_FONTSIZE)
        ax2.tick_params(axis='y', which='major', labelsize=TICK_LABEL_FONTSIZE, labelleft=False)
        ax3.tick_params(axis='y', which='major', labelsize=TICK_LABEL_FONTSIZE, labelleft=False)
    
    # Save figure
    os.makedirs('output/figures', exist_ok=True)
    plt.savefig('output/figures/figure_5.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("New Figure 5 created successfully!")
    print(f"Panel A (Precipitation): {len(precip_data)} data points")
    if not p_e_data.empty:
        print(f"Panel B (P-E vs SM): {len(p_e_data)} CMIP6 models")
    if mlr_results:
        print(f"Panel C (MLR: Soil Depth + P-E): {len(mlr_results['y_true'])} CMIP6 models")

if __name__ == '__main__':
    main()
