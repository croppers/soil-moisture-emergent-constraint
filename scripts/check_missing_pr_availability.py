#!/usr/bin/env python3
"""
Check Pangeo Google Cloud for precipitation data availability
for the 11 CMIP6 models that have SM but no PR files.
"""

import intake
import pandas as pd

# Models with SM but no PR files
MISSING_MODELS = [
    'ACCESS-CM2',
    'BCC-CSM2-MR',
    'CESM2',
    'CMCC-CM2-SR5',
    'CMCC-ESM2',
    'CNRM-CM6-1',
    'CNRM-ESM2-1',
    'CanESM5',
    'CanESM5-1',
    'EC-Earth3',
    'EC-Earth3-Veg'
]

PANGEO_CATALOG_URL = 'https://storage.googleapis.com/cmip6/pangeo-cmip6.json'

def check_model_availability(catalog, model_name, experiment='historical'):
    """Check if precipitation data is available for a model and experiment."""
    try:
        query = {
            'activity_id': 'CMIP' if experiment == 'historical' else 'ScenarioMIP',
            'experiment_id': experiment,
            'table_id': 'Amon',
            'variable_id': 'pr',
            'source_id': model_name
        }
        
        subset = catalog.search(**query)
        
        if len(subset.df) == 0:
            return None, []
        
        # Get available variants
        variants = sorted(subset.df['member_id'].unique())
        
        # Get time ranges
        time_info = []
        if 'time_range' in subset.df.columns:
            time_ranges = subset.df['time_range'].unique()
            time_info = sorted([str(tr) for tr in time_ranges])
        
        return len(subset.df), variants, time_info
        
    except Exception as e:
        return None, [], []

def main():
    print("=" * 80)
    print("Checking Pangeo Google Cloud for Precipitation Data Availability")
    print("=" * 80)
    print(f"\nChecking {len(MISSING_MODELS)} models...")
    print(f"Catalog URL: {PANGEO_CATALOG_URL}\n")
    
    # Load catalog
    print("Loading Pangeo CMIP6 catalog...")
    try:
        import warnings
        warnings.filterwarnings('ignore')
        catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)
        print(f"✓ Catalog loaded with {len(catalog.df)} entries\n")
    except Exception as e:
        print(f"✗ Error loading catalog: {e}")
        print("\nTrying alternative method...")
        try:
            # Try using intake directly
            import intake
            cat = intake.open_catalog(PANGEO_CATALOG_URL)
            # Convert to searchable format
            import pandas as pd
            # Try to get the dataframe directly
            if hasattr(cat, 'df'):
                catalog = cat
            else:
                print("Could not access catalog in expected format")
                return
        except Exception as e2:
            print(f"✗ Alternative method also failed: {e2}")
            return
    
    # Check each model
    results = []
    
    for model_name in MISSING_MODELS:
        print(f"Checking {model_name}...")
        
        # Check historical
        hist_result = check_model_availability(catalog, model_name, 'historical')
        if hist_result[0] is not None:
            hist_count, hist_variants, hist_times = hist_result
            print(f"  Historical: ✓ {hist_count} datasets, {len(hist_variants)} variant(s): {hist_variants[:3]}{'...' if len(hist_variants) > 3 else ''}")
            if hist_times:
                print(f"    Time ranges: {hist_times[:3]}{'...' if len(hist_times) > 3 else ''}")
        else:
            print(f"  Historical: ✗ No data found")
            hist_count, hist_variants, hist_times = 0, [], []
        
        # Check ssp370
        ssp370_result = check_model_availability(catalog, model_name, 'ssp370')
        if ssp370_result[0] is not None:
            ssp370_count, ssp370_variants, ssp370_times = ssp370_result
            print(f"  SSP370:     ✓ {ssp370_count} datasets, {len(ssp370_variants)} variant(s): {ssp370_variants[:3]}{'...' if len(ssp370_variants) > 3 else ''}")
            if ssp370_times:
                print(f"    Time ranges: {ssp370_times[:3]}{'...' if len(ssp370_times) > 3 else ''}")
        else:
            print(f"  SSP370:     ✗ No data found")
            ssp370_count, ssp370_variants, ssp370_times = 0, [], []
        
        # Check if both are available
        has_both = (hist_count > 0) and (ssp370_count > 0)
        status = "✓ Available" if has_both else "✗ Missing"
        
        results.append({
            'model': model_name,
            'historical_available': hist_count > 0,
            'historical_count': hist_count,
            'historical_variants': len(hist_variants),
            'ssp370_available': ssp370_count > 0,
            'ssp370_count': ssp370_count,
            'ssp370_variants': len(ssp370_variants),
            'has_both': has_both,
            'status': status
        })
        
        print(f"  Status: {status}\n")
    
    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    available_both = [r for r in results if r['has_both']]
    available_hist_only = [r for r in results if r['historical_available'] and not r['ssp370_available']]
    available_ssp370_only = [r for r in results if r['ssp370_available'] and not r['historical_available']]
    not_available = [r for r in results if not r['historical_available'] and not r['ssp370_available']]
    
    print(f"\nModels with BOTH historical and ssp370: {len(available_both)}")
    for r in available_both:
        print(f"  ✓ {r['model']}")
    
    print(f"\nModels with historical ONLY: {len(available_hist_only)}")
    for r in available_hist_only:
        print(f"  ⚠ {r['model']} (missing ssp370)")
    
    print(f"\nModels with ssp370 ONLY: {len(available_ssp370_only)}")
    for r in available_ssp370_only:
        print(f"  ⚠ {r['model']} (missing historical)")
    
    print(f"\nModels with NO precipitation data: {len(not_available)}")
    for r in not_available:
        print(f"  ✗ {r['model']}")
    
    # Create summary table
    print("\n" + "=" * 80)
    print("DETAILED TABLE")
    print("=" * 80)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    
    print(f"\n\nTotal models that could be added: {len(available_both)}")

if __name__ == '__main__':
    main()

