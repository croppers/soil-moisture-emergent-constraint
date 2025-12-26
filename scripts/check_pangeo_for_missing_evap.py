#!/usr/bin/env python3
"""
Check if missing evaporation models are available in Pangeo catalog.
If not, provide instructions for ESGF download.
"""

import intake
import sys

# Missing models
MISSING_MODELS = ['CanESM5-1', 'KACE-1-0-G', 'UKESM1-0-LL']

PANGEO_CATALOG_URL = 'https://storage.googleapis.com/cmip6/pangeo-cmip6.json'

def main():
    print("=" * 80)
    print("Checking Pangeo Catalog for Missing Evaporation Models")
    print("=" * 80)
    print(f"\nModels to check: {', '.join(MISSING_MODELS)}")
    print(f"Variable: evspsbl (evaporation)")
    print(f"Catalog: {PANGEO_CATALOG_URL}\n")
    
    try:
        print("Loading Pangeo catalog...")
        catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)
        print(f"✓ Catalog loaded with {len(catalog.df)} entries\n")
    except Exception as e:
        print(f"✗ Error loading catalog: {e}")
        return
    
    results = {}
    
    for model in MISSING_MODELS:
        print(f"Checking {model}...")
        
        # Check historical
        hist_subset = catalog.search(
            activity_id='CMIP',
            experiment_id='historical',
            table_id='Amon',
            variable_id='evspsbl',
            source_id=model
        )
        
        hist_available = len(hist_subset.df) > 0
        if hist_available:
            variants = hist_subset.df['member_id'].unique()
            print(f"  Historical: ✓ Available ({len(hist_subset.df)} datasets, variants: {list(variants)[:3]})")
        else:
            print(f"  Historical: ✗ Not available")
        
        # Check ssp370
        ssp370_subset = catalog.search(
            activity_id='ScenarioMIP',
            experiment_id='ssp370',
            table_id='Amon',
            variable_id='evspsbl',
            source_id=model
        )
        
        ssp370_available = len(ssp370_subset.df) > 0
        if ssp370_available:
            variants = ssp370_subset.df['member_id'].unique()
            print(f"  SSP370:     ✓ Available ({len(ssp370_subset.df)} datasets, variants: {list(variants)[:3]})")
        else:
            print(f"  SSP370:     ✗ Not available")
        
        results[model] = {
            'historical': hist_available,
            'ssp370': ssp370_available,
            'has_both': hist_available and ssp370_available
        }
        print()
    
    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    pangeo_available = [m for m, r in results.items() if r['has_both']]
    pangeo_partial = [m for m, r in results.items() if (r['historical'] or r['ssp370']) and not r['has_both']]
    pangeo_missing = [m for m, r in results.items() if not r['historical'] and not r['ssp370']]
    
    if pangeo_available:
        print(f"\n✓ Available in Pangeo (can use existing download script): {len(pangeo_available)}")
        for m in pangeo_available:
            print(f"  - {m}")
        print(f"\n  To download, run:")
        print(f"    python scripts/download_cmip6_evap_pangeo.py")
        print(f"  (These models should now work)")
    
    if pangeo_partial:
        print(f"\n⚠ Partially available in Pangeo: {len(pangeo_partial)}")
        for m in pangeo_partial:
            r = results[m]
            parts = []
            if r['historical']:
                parts.append('historical')
            if r['ssp370']:
                parts.append('ssp370')
            print(f"  - {m} ({', '.join(parts)} only)")
    
    if pangeo_missing:
        print(f"\n✗ NOT available in Pangeo (need ESGF download): {len(pangeo_missing)}")
        for m in pangeo_missing:
            print(f"  - {m}")
        print(f"\n  These models need to be downloaded from ESGF.")
        print(f"  See: scripts/MISSING_EVAP_DOWNLOAD_GUIDE.md")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    main()








