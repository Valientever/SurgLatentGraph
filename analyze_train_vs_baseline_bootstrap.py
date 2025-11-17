#!/usr/bin/env python3
"""
analyze_train_vs_baseline_bootstrap.py

Automated paired significance testing comparing:
  - Model trained on clean data (baseline)
  - Model trained on each corrupted dataset

For each corruption & each metric, runs a Wilcoxon signed‑rank test across all videos,
and logs a table with columns:

  metric | pairs | median | train_condition | test_condition | difference |
  wilcoxon_stat | p-value | significance | ci_lower | ci_upper

95% Confidence Intervals calculated using bootstrap method.

Usage:
  python analyze_train_vs_baseline_bootstrap.py \
    --input metrics_endo_1/consolidated_metrics.csv \
    --log   metrics_endo_1/statistical_analysis_bootstrap.txt \
    [--alpha 0.05] \
    [--bootstrap_iterations 10000]
"""
import argparse
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
import sys

def parse_args():
    p = argparse.ArgumentParser(
        description="Compare clean‑trained vs corruption‑trained on corrupted data with bootstrap CIs"
    )
    p.add_argument('-i','--input', required=True,
                   help='CSV with columns: video_id,train_condition,test_condition,metric,score')
    p.add_argument('-l','--log',   required=True,
                   help='Output log text file path')
    p.add_argument('-a','--alpha', type=float, default=0.05,
                   help='Significance level (default 0.05)')
    p.add_argument('-b','--bootstrap_iterations', type=int, default=10000,
                   help='Number of bootstrap iterations for CI calculation (default 10000)')
    p.add_argument('--ci_level', type=float, default=0.95,
                   help='Confidence interval level (default 0.95)')
    return p.parse_args()

def load_and_validate(path):
    """Load and validate the CSV file"""
    df = pd.read_csv(path)
    req = {'video_id','train_condition','test_condition','metric','score'}
    if not req.issubset(df.columns):
        print(f"ERROR: CSV must contain columns: {req}")
        print(f"Found columns: {df.columns.tolist()}")
        sys.exit(1)
    
    print(f"✅ Loaded {len(df)} rows")
    print(f"   Videos: {df['video_id'].nunique()}")
    print(f"   Train conditions: {sorted(df['train_condition'].unique())}")
    print(f"   Test conditions: {sorted(df['test_condition'].unique())}")
    print(f"   Metrics: {sorted(df['metric'].unique())}")
    
    return df

def detect_corruptions_and_metrics(df):
    """Identify corruption types and metrics for analysis"""
    metrics = sorted(df['metric'].unique())
    
    # Get test conditions that are corruptions (exclude 'none'/'clean')
    test_conds = sorted(df['test_condition'].unique())
    corruptions = [c for c in test_conds if c not in ['none', 'clean']]
    
    print(f"\n🔍 Detected {len(corruptions)} corruption types for analysis:")
    for corr in corruptions:
        print(f"   - {corr}")
    
    return corruptions, metrics

def bootstrap_ci_for_paired_difference(clean_vals, corr_vals, n_iterations=10000, ci_level=0.95):
    """
    Calculate bootstrap confidence interval for paired differences.
    
    Parameters:
    - clean_vals: array of baseline (clean-trained) scores
    - corr_vals: array of corruption-trained scores
    - n_iterations: number of bootstrap samples
    - ci_level: confidence level (default 0.95 for 95% CI)
    
    Returns:
    - (ci_lower, ci_upper): confidence interval bounds for the difference
    """
    n = len(clean_vals)
    differences = corr_vals - clean_vals
    
    # Store bootstrap difference medians
    boot_diff_medians = []
    
    np.random.seed(42)  # For reproducibility
    
    for _ in range(n_iterations):
        # Resample with replacement
        indices = np.random.choice(n, size=n, replace=True)
        boot_clean = clean_vals[indices]
        boot_corr = corr_vals[indices]
        boot_diff = boot_corr - boot_clean
        
        # Calculate median of differences
        boot_diff_medians.append(np.median(boot_diff))
    
    # Calculate percentile-based CI
    alpha = 1 - ci_level
    ci_lower = np.percentile(boot_diff_medians, 100 * alpha / 2)
    ci_upper = np.percentile(boot_diff_medians, 100 * (1 - alpha / 2))
    
    return ci_lower, ci_upper

def run_tests(df, corruptions, metrics, alpha, logf, bootstrap_iterations=10000, ci_level=0.95):
    """Run Wilcoxon tests with bootstrap CIs for all corruption-metric combinations"""
    
    logf.write("# Train vs Baseline Significance Analysis (with Bootstrap CIs)\n")
    logf.write(f"# Comparing: Clean-trained (baseline) vs Corruption-trained models\n")
    logf.write(f"# Testing on: Corrupted test data\n")
    logf.write(f"# Alpha = {alpha}\n")
    logf.write(f"# Bootstrap iterations = {bootstrap_iterations}\n")
    logf.write(f"# Confidence interval level = {ci_level*100:.0f}%\n\n")

    all_results = []

    for corr in corruptions:
        # Get data for this corruption test condition
        subset = df[df['test_condition']==corr]
        
        # Check if we have both clean and corruption-trained data
        train_conditions = subset['train_condition'].unique()
        
        if 'none' not in train_conditions:
            logf.write(f"⚠️  Skipping {corr}: No clean-trained baseline data\n\n")
            continue
            
        if corr not in train_conditions:
            logf.write(f"⚠️  Skipping {corr}: No corruption-trained data\n\n")
            continue
        
        rows = []
        for m in metrics:
            sub = subset[subset['metric']==m]
            
            # Pivot to get clean vs corruption-trained scores
            wide = sub.pivot(index='video_id', columns='train_condition', values='score')
            
            # Check if both conditions exist
            if 'none' not in wide.columns or corr not in wide.columns:
                continue
            
            # Get paired data (drop NaN)
            paired_data = wide[['none', corr]].dropna()
            
            if len(paired_data) < 3:
                continue  # Need at least 3 pairs for meaningful test
            
            clean_vals = paired_data['none'].values
            corr_vals  = paired_data[corr].values

            # Calculate statistics
            med_clean = np.median(clean_vals)
            med_corr = np.median(corr_vals)
            
            # Calculate difference as median of paired differences (correct approach)
            paired_diffs = corr_vals - clean_vals
            diff = np.median(paired_diffs)
            
            # Wilcoxon signed-rank test
            try:
                stat, p = wilcoxon(clean_vals, corr_vals)
            except Exception as e:
                print(f"⚠️  Error in Wilcoxon test for {corr}/{m}: {e}")
                continue
            
            sig = p < alpha
            
            # Calculate bootstrap confidence interval
            ci_lower, ci_upper = bootstrap_ci_for_paired_difference(
                clean_vals, corr_vals, 
                n_iterations=bootstrap_iterations,
                ci_level=ci_level
            )

            rows.append({
                'metric':          m,
                'pairs':           len(clean_vals),
                'median_clean':    med_clean,
                'median_trained':  med_corr,
                'train_condition': corr,
                'test_condition':  corr,
                'difference':      diff,
                'ci_lower':        ci_lower,
                'ci_upper':        ci_upper,
                'wilcoxon_stat':   stat,
                'p-value':         p,
                'significance':    sig
            })

        if not rows:
            logf.write(f"⚠️  No valid comparisons for {corr}\n\n")
            continue

        table = pd.DataFrame(rows, columns=[
            'metric','pairs','median_clean','median_trained','train_condition','test_condition',
            'difference','ci_lower','ci_upper','wilcoxon_stat','p-value','significance'
        ])
        
        logf.write(f"{'='*100}\n")
        logf.write(f"CORRUPTION: {corr}\n")
        logf.write(f"{'='*100}\n")
        logf.write(table.to_string(index=False, float_format="%.4f"))
        logf.write("\n\n")
        
        # Add interpretation section
        sig_count = table['significance'].sum()
        total_count = len(table)
        
        logf.write(f"Summary for {corr}:\n")
        logf.write(f"  Total metrics tested: {total_count}\n")
        logf.write(f"  Significant results: {sig_count} ({sig_count/total_count*100:.1f}%)\n")
        
        # Direction analysis
        improvements = table[(table['significance']) & (table['difference'] > 0)]
        degradations = table[(table['significance']) & (table['difference'] < 0)]
        
        logf.write(f"  Significant improvements (corruption training helps): {len(improvements)}\n")
        logf.write(f"  Significant degradations (corruption training hurts): {len(degradations)}\n")
        
        # CI interpretation
        ci_excludes_zero = table[
            (table['significance']) & 
            ((table['ci_lower'] > 0) | (table['ci_upper'] < 0))
        ]
        logf.write(f"  CIs excluding zero (robust effects): {len(ci_excludes_zero)}\n")
        logf.write("\n")
        
        all_results.append({
            'corruption': corr,
            'total': total_count,
            'significant': sig_count,
            'improvements': len(improvements),
            'degradations': len(degradations)
        })
    
    # Overall summary
    logf.write(f"\n{'='*100}\n")
    logf.write(f"OVERALL SUMMARY\n")
    logf.write(f"{'='*100}\n\n")
    
    total_tests = sum(r['total'] for r in all_results)
    total_sig = sum(r['significant'] for r in all_results)
    total_improvements = sum(r['improvements'] for r in all_results)
    total_degradations = sum(r['degradations'] for r in all_results)
    
    logf.write(f"Total statistical tests performed: {total_tests}\n")
    logf.write(f"Significant results (α={alpha}): {total_sig} ({total_sig/total_tests*100:.1f}%)\n")
    logf.write(f"Significant improvements: {total_improvements}\n")
    logf.write(f"Significant degradations: {total_degradations}\n\n")
    
    logf.write("Per-corruption breakdown:\n")
    for r in all_results:
        rate = r['significant']/r['total']*100 if r['total'] > 0 else 0
        logf.write(f"  {r['corruption']:<20}: {r['significant']}/{r['total']} significant "
                   f"({rate:.1f}%) | +{r['improvements']} improvements, -{r['degradations']} degradations\n")

def main():
    args = parse_args()
    
    print("🔬 Bootstrap Statistical Analysis")
    print("=" * 60)
    
    # Load data
    df = load_and_validate(args.input)
    
    # Detect corruptions and metrics
    corruptions, metrics = detect_corruptions_and_metrics(df)
    
    if not corruptions:
        print("❌ No corruption types found for analysis!")
        sys.exit(1)

    print(f"\n🧪 Running statistical analysis...")
    print(f"   Bootstrap iterations: {args.bootstrap_iterations}")
    print(f"   Confidence level: {args.ci_level*100:.0f}%")
    print(f"   Significance level (α): {args.alpha}")
    
    # Run tests and write results
    with open(args.log,'w') as logf:
        run_tests(df, corruptions, metrics, args.alpha, logf, 
                 args.bootstrap_iterations, args.ci_level)
    
    print(f"\n✅ Analysis complete!")
    print(f"📄 Results saved to: {args.log}")

if __name__=='__main__':
    main()
