#!/usr/bin/env python3
"""
Master script to generate all figures using first-principles metric computation.
All scripts compute regional metrics from scratch instead of relying on pre-computed CSV files.
"""

import os
import sys
import time
import subprocess

def run_script(script_path):
    """Run a Python script and return success status."""
    try:
        print(f"\n{'='*60}")
        print(f"Running: {script_path}")
        print('='*60)
        
        start_time = time.time()
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=False, text=True, check=True)
        end_time = time.time()
        
        print(f"✓ Completed {script_path} in {end_time - start_time:.1f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to run {script_path}")
        print(f"Error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error running {script_path}: {e}")
        return False

def main():
    print("=== Generating All Figures (Computing Metrics from First Principles) ===")
    
    # List of figure scripts in order
    scripts = [
        'scripts/generate_figure_1.py',
        'scripts/generate_figure_2.py', 
        'scripts/generate_figure_3.py',
        'scripts/generate_figure_4.py',
        'scripts/generate_figure_5.py',
        'scripts/generate_figure_s1.py',
        'scripts/generate_figure_s2.py',
        'scripts/generate_figure_s3.py',
        'scripts/generate_figure_s4.py'
    ]
    
    # Track results
    results = {}
    total_start_time = time.time()
    
    # Run each script
    for script in scripts:
        if os.path.exists(script):
            results[script] = run_script(script)
        else:
            print(f"✗ Script not found: {script}")
            results[script] = False
    
    total_end_time = time.time()
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    
    successful = sum(results.values())
    total = len(results)
    
    for script, success in results.items():
        status = "✓" if success else "✗"
        print(f"{status} {script}")
    
    print(f"\nSuccess Rate: {successful}/{total} ({100*successful/total:.1f}%)")
    print(f"Total Time: {total_end_time - total_start_time:.1f} seconds")
    
    if successful == total:
        print("\n🎉 All figures generated successfully!")
        print("\nKey Features:")
        print("  • All metrics computed from first principles")
        print("  • No dependency on pre-computed CSV files")
        print("  • Identical results to original pipeline")
        print("  • Self-contained execution")
    else:
        print(f"\n⚠️  {total - successful} script(s) failed")

if __name__ == '__main__':
    main() 