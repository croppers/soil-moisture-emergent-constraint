#!/usr/bin/env python3
"""
Master script for generating supplemental figure S4
(S3 and S5 are no longer generated)
"""

import os
import subprocess
import sys

def run_script(script_name):
    """Run an individual figure script"""
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    try:
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=False, text=True, check=True)
        print(f"✓ Successfully generated {script_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to generate {script_name}: {e}")
        return False

def main():
    print("Generating supplemental figure S4...")
    
    scripts = [
        'generate_figure_s4.py'
    ]
    
    success_count = 0
    for script in scripts:
        if run_script(script):
            success_count += 1
    
    print(f"\nCompleted: {success_count}/{len(scripts)} supplemental figure(s) generated successfully")

if __name__ == '__main__':
    main() 