"""
Comprehensive script to run all three corruption tasks:
1. Train model with corruptions
2. Test corruption-trained model
3. Test clean-trained model with corruptions
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"COMMAND: {cmd}")
    print(f"{'='*60}")
    
    result = subprocess.run(cmd, shell=True, capture_output=False)
    if result.returncode != 0:
        print(f"❌ ERROR: {description} failed with return code {result.returncode}")
        return False
    else:
        print(f"✅ SUCCESS: {description} completed")
        return True

def main():
    parser = argparse.ArgumentParser(description='Run corruption robustness evaluation')
    parser.add_argument('--corruption', default='gaussian_noise', 
                       choices=['gaussian_noise', 'motion_blur', 'defocus_blur', 
                               'uneven_illumination', 'smoke_effect', 'random_corruptions'],
                       help='Corruption type to test')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
    
    args = parser.parse_args()
    
    print(f"🚀 STARTING CORRUPTION ROBUSTNESS EVALUATION")
    print(f"📊 Corruption type: {args.corruption}")
    print(f"⏱️  Training epochs: {args.epochs}")
    
    # Task 1: Train model with corruptions
    print(f"\n🎯 TASK 1: Training model WITH {args.corruption} corruption")
    cmd1 = f"./run_train_test.sh --mode train --model ds_faster --epochs {args.epochs} --train-corruption {args.corruption}"
    if not run_command(cmd1, f"Training with {args.corruption} corruption"):
        return False
    
    # Task 2: Test the corruption-trained model (on clean data)
    print(f"\n🎯 TASK 2: Testing {args.corruption}-trained model on CLEAN data")
    cmd2 = f"./run_train_test.sh --mode test --model ds_faster --test-corruption none"
    if not run_command(cmd2, f"Testing {args.corruption}-trained model on clean data"):
        return False
    
    # Task 3: Test clean-trained model with corruptions
    print(f"\n🎯 TASK 3: Testing CLEAN-trained model with {args.corruption} corruption")
    # First train a clean model
    cmd3a = f"./run_train_test.sh --mode train --model ds_faster --epochs {args.epochs} --train-corruption none"
    if not run_command(cmd3a, "Training clean model"):
        return False
    
    # Then test it with corruptions
    cmd3b = f"./run_train_test.sh --mode test --model ds_faster --test-corruption {args.corruption}"
    if not run_command(cmd3b, f"Testing clean model with {args.corruption} corruption"):
        return False
    
    print(f"📁 Check results/ directory for outputs")
    print(f"📊 Check results/corruption_comparison.csv for metrics comparison")
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
