#!/usr/bin/env python3
"""
Check if PR variants match SM variants and if all are Amon
"""

from pathlib import Path
from collections import defaultdict
import requests
import time

# Get SM variants for the 11 models
cmip6_dir = None
for d in ['../model_data/cmip6', 'data/model_data/cmip6', '../data/model_data/cmip6']:
    if Path(d).exists():
        cmip6_dir = Path(d)
        break

sm_files = list(cmip6_dir.glob('*mrso*.nc')) + list(cmip6_dir.glob('*mrsos*.nc'))
if not sm_files:
    sm_files = list(cmip6_dir.glob('*/*mrso*.nc')) + list(cmip6_dir.glob('*/*mrsos*.nc'))

sm_models_variants = defaultdict(set)
for f in sm_files:
    parts = f.name.split('_')
    if len(parts) >= 5:
        model_name = parts[2]
        variant = parts[4] if len(parts) > 4 else 'unknown'
        sm_models_variants[model_name].add(variant)

# Models to check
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

ESGF_BASE_URL = 'https://esgf-node.llnl.gov/esg-search/search'

def search_esgf(model_name, experiment='historical'):
    params = {
        'project': 'CMIP6',
        'experiment_id': experiment,
        'variable_id': 'pr',
        'frequency': 'mon',
        'table_id': 'Amon',
        'source_id': model_name,
        'format': 'application/solr+json',
        'limit': 100
    }
    
    try:
        response = requests.get(ESGF_BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if 'response' in data and 'docs' in data['response']:
            docs = data['response']['docs']
            return docs
        return []
    except:
        return []

print('=' * 80)
print('Checking Variant Matching and Amon Frequency')
print('=' * 80)

results = []

for model in MISSING_MODELS:
    sm_variants = sorted(sm_models_variants.get(model, []))
    print(f'\n{model}:')
    print(f'  SM variants: {sm_variants}')
    
    # Check historical
    hist_docs = search_esgf(model, 'historical')
    hist_amon = True
    hist_variants = set()
    hist_table_ids = set()
    
    if hist_docs:
        for doc in hist_docs:
            # Check table_id
            if 'table_id' in doc:
                val = doc['table_id']
                if isinstance(val, list):
                    hist_table_ids.update(val)
                    if not all('Amon' in str(v) for v in val):
                        hist_amon = False
                else:
                    hist_table_ids.add(val)
                    if 'Amon' not in str(val):
                        hist_amon = False
            
            # Get variants
            if 'member_id' in doc:
                val = doc['member_id']
                if isinstance(val, list):
                    hist_variants.update(val)
                else:
                    hist_variants.add(val)
            if 'variant_label' in doc:
                val = doc['variant_label']
                if isinstance(val, list):
                    hist_variants.update(val)
                else:
                    hist_variants.add(val)
        
        hist_variants = sorted(list(hist_variants))
        hist_table_ids = sorted(list(hist_table_ids))
        matching_hist = set(sm_variants) & set(hist_variants)
        
        print(f'  Historical PR: {len(hist_docs)} datasets')
        variant_str = f'{hist_variants[:5]}...' if len(hist_variants) > 5 else str(hist_variants)
        print(f'    Variants: {variant_str}')
        print(f'    Table IDs: {hist_table_ids}')
        print(f'    All Amon: {hist_amon}')
        if matching_hist:
            print(f'    ✓ Matching SM variants: {sorted(matching_hist)}')
        else:
            print(f'    ✗ No matching SM variants')
    
    time.sleep(0.5)
    
    # Check ssp370
    ssp370_docs = search_esgf(model, 'ssp370')
    ssp370_amon = True
    ssp370_variants = set()
    ssp370_table_ids = set()
    
    if ssp370_docs:
        for doc in ssp370_docs:
            # Check table_id
            if 'table_id' in doc:
                val = doc['table_id']
                if isinstance(val, list):
                    ssp370_table_ids.update(val)
                    if not all('Amon' in str(v) for v in val):
                        ssp370_amon = False
                else:
                    ssp370_table_ids.add(val)
                    if 'Amon' not in str(val):
                        ssp370_amon = False
            
            # Get variants
            if 'member_id' in doc:
                val = doc['member_id']
                if isinstance(val, list):
                    ssp370_variants.update(val)
                else:
                    ssp370_variants.add(val)
            if 'variant_label' in doc:
                val = doc['variant_label']
                if isinstance(val, list):
                    ssp370_variants.update(val)
                else:
                    ssp370_variants.add(val)
        
        ssp370_variants = sorted(list(ssp370_variants))
        ssp370_table_ids = sorted(list(ssp370_table_ids))
        matching_ssp370 = set(sm_variants) & set(ssp370_variants)
        
        print(f'  SSP370 PR: {len(ssp370_docs)} datasets')
        variant_str = f'{ssp370_variants[:5]}...' if len(ssp370_variants) > 5 else str(ssp370_variants)
        print(f'    Variants: {variant_str}')
        print(f'    Table IDs: {ssp370_table_ids}')
        print(f'    All Amon: {ssp370_amon}')
        if matching_ssp370:
            print(f'    ✓ Matching SM variants: {sorted(matching_ssp370)}')
        else:
            print(f'    ✗ No matching SM variants')
    
    # Store results
    has_matching_hist = len(matching_hist) > 0 if hist_docs else False
    has_matching_ssp370 = len(matching_ssp370) > 0 if ssp370_docs else False
    
    results.append({
        'model': model,
        'sm_variants': sm_variants,
        'hist_amon': hist_amon,
        'hist_has_matching': has_matching_hist,
        'hist_matching_variants': sorted(matching_hist) if hist_docs else [],
        'ssp370_amon': ssp370_amon,
        'ssp370_has_matching': has_matching_ssp370,
        'ssp370_matching_variants': sorted(matching_ssp370) if ssp370_docs else []
    })
    
    time.sleep(0.5)

# Summary
print('\n' + '=' * 80)
print('SUMMARY')
print('=' * 80)

all_amon = all(r['hist_amon'] and r['ssp370_amon'] for r in results)
all_matching = all(r['hist_has_matching'] and r['ssp370_has_matching'] for r in results)

print(f'\nAll datasets are Amon: {all_amon}')
print(f'All models have matching variants: {all_matching}')

print('\nModels with matching variants in BOTH historical and ssp370:')
for r in results:
    if r['hist_has_matching'] and r['ssp370_has_matching']:
        print(f'  ✓ {r["model"]}: hist={r["hist_matching_variants"]}, ssp370={r["ssp370_matching_variants"]}')

print('\nModels missing matching variants:')
for r in results:
    if not (r['hist_has_matching'] and r['ssp370_has_matching']):
        print(f'  ✗ {r["model"]}: hist_match={r["hist_has_matching"]}, ssp370_match={r["ssp370_has_matching"]}')

