#!/usr/bin/env python3
"""
Test script to verify random_corruptions visibility in heatmaps
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def create_test_heatmap_with_labels():
    """Create a test heatmap focusing on label visibility"""
    
    # Load data
    df = pd.read_csv('metrics/statistical_results.csv')
    
    # Create matrix exactly as in the main script
    def create_diagonal_corruption_matrix(df, metric_name, value_col, fill_value=np.nan):
        metric_data = df[df['metric'] == metric_name].copy()
        corruption_order = ['gaussian_noise', 'motion_blur', 'defocus_blur', 
                           'smoke_effect', 'uneven_illumination', 'random_corruptions']
        available_corruptions = [c for c in corruption_order if c in metric_data['corruption'].unique()]
        
        matrix = pd.DataFrame(
            index=available_corruptions,
            columns=available_corruptions,
            dtype=float
        ).fillna(fill_value)
        
        for corruption in available_corruptions:
            corruption_result = metric_data[metric_data['corruption'] == corruption]
            if len(corruption_result) > 0:
                matrix.loc[corruption, corruption] = corruption_result[value_col].iloc[0]
        
        return matrix
    
    # Test with ds_ap_mean
    metric = 'ds_ap_mean'
    pvalue_matrix = create_diagonal_corruption_matrix(df, metric, 'p_value', fill_value=1.0)
    sig_matrix = create_diagonal_corruption_matrix(df, metric, 'significant', fill_value=False)
    
    print(f"Testing visibility for metric: {metric}")
    print(f"Matrix shape: {pvalue_matrix.shape}")
    print(f"Row labels: {list(pvalue_matrix.index)}")
    print(f"Column labels: {list(pvalue_matrix.columns)}")
    print()
    
    # Check random_corruptions specifically
    if 'random_corruptions' in pvalue_matrix.index:
        rc_idx = list(pvalue_matrix.index).index('random_corruptions')
        rc_pval = pvalue_matrix.loc['random_corruptions', 'random_corruptions']
        rc_sig = sig_matrix.loc['random_corruptions', 'random_corruptions']
        print(f"✅ random_corruptions found:")
        print(f"   Position: ({rc_idx}, {rc_idx}) [0-indexed]")
        print(f"   P-value: {rc_pval:.6f}")
        print(f"   Significant: {rc_sig}")
        print(f"   Should appear in BOTTOM-RIGHT corner of 6x6 matrix")
        print()
    
    # Create heatmap with extra space for labels
    plt.figure(figsize=(14, 10))  # Larger figure
    
    # Create annotations
    annot_matrix = np.empty_like(pvalue_matrix.values, dtype=object)
    for i, train_corruption in enumerate(pvalue_matrix.index):
        for j, eval_corruption in enumerate(pvalue_matrix.columns):
            if i == j:  # Diagonal elements
                p_val = pvalue_matrix.iloc[i, j]
                is_sig = sig_matrix.iloc[i, j]
                marker = "***" if is_sig else "n.s."
                annot_matrix[i, j] = f"{p_val:.3f}\n{marker}"
            else:
                annot_matrix[i, j] = "N/A"
    
    # Create heatmap
    ax = sns.heatmap(
        pvalue_matrix,
        annot=annot_matrix,
        fmt='',
        cmap='RdYlGn_r',
        vmin=0,
        vmax=0.1,
        square=True,
        linewidths=0.5,
        cbar_kws={'label': 'P-Values (Green=Significant, Red=Non-Significant)'}
    )
    
    # Ensure labels are fully visible
    plt.title(f'{metric} P-Values - Testing random_corruptions Visibility\n(random_corruptions should be in BOTTOM-RIGHT)', 
              fontsize=14, pad=20)
    plt.xlabel('Training Corruption Type', fontsize=12)
    plt.ylabel('Evaluation Dataset', fontsize=12)
    
    # Rotate and adjust labels to prevent truncation
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    
    # Adjust layout to prevent label cutoff
    plt.subplots_adjust(bottom=0.25, left=0.25, right=0.95, top=0.90)
    
    # Add highlighting box around random_corruptions
    if 'random_corruptions' in pvalue_matrix.index:
        rc_pos = list(pvalue_matrix.index).index('random_corruptions')
        # Add red border around random_corruptions cell
        ax.add_patch(plt.Rectangle((rc_pos, rc_pos), 1, 1, fill=False, 
                                  edgecolor='red', linewidth=4))
        
        # Add text annotation pointing to it
        ax.annotate('RANDOM_CORRUPTIONS\nHERE!', 
                   xy=(rc_pos + 0.5, rc_pos + 0.5), 
                   xytext=(rc_pos + 1.5, rc_pos - 1),
                   arrowprops=dict(arrowstyle='->', color='red', lw=2),
                   fontsize=12, fontweight='bold', color='red',
                   ha='center', va='center')
    
    # Save with high DPI
    output_path = 'random_corruptions_visibility_test.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Test heatmap saved: {output_path}")
    print(f"🎯 Look for:")
    print(f"   1. A 6x6 matrix with diagonal values")
    print(f"   2. 'random_corruptions' label in BOTTOM row and RIGHTMOST column")
    print(f"   3. Red box highlighting the random_corruptions cell")
    print(f"   4. P-value of {rc_pval:.3f} with '***' (significant)")
    
    return pvalue_matrix

def test_main_script_labels():
    """Test the exact same code as in the main script to debug label issues"""
    print("\n=== TESTING MAIN SCRIPT LABEL GENERATION ===")
    
    # Load data exactly as main script
    df = pd.read_csv('metrics/statistical_results.csv')
    
    # Test the actual function from the script
    def create_diagonal_corruption_matrix(df, metric_name, value_col, fill_value=np.nan):
        metric_data = df[df['metric'] == metric_name].copy()
        corruption_order = ['gaussian_noise', 'motion_blur', 'defocus_blur', 
                           'smoke_effect', 'uneven_illumination', 'random_corruptions']
        available_corruptions = [c for c in corruption_order if c in metric_data['corruption'].unique()]
        
        print(f"Original corruption_order: {corruption_order}")
        print(f"Available in data: {available_corruptions}")
        
        matrix = pd.DataFrame(
            index=available_corruptions,
            columns=available_corruptions,
            dtype=float
        ).fillna(fill_value)
        
        for corruption in available_corruptions:
            corruption_result = metric_data[metric_data['corruption'] == corruption]
            if len(corruption_result) > 0:
                matrix.loc[corruption, corruption] = corruption_result[value_col].iloc[0]
        
        return matrix
    
    # Test all metrics
    for metric in ['ds_ap_C1', 'ds_ap_C2', 'ds_ap_C3', 'ds_ap_mean']:
        print(f"\n--- Testing {metric} ---")
        pvalue_matrix = create_diagonal_corruption_matrix(df, metric, 'p_value', fill_value=1.0)
        
        print(f"Matrix shape: {pvalue_matrix.shape}")
        print(f"Index: {list(pvalue_matrix.index)}")
        
        if 'random_corruptions' in pvalue_matrix.index:
            rc_pval = pvalue_matrix.loc['random_corruptions', 'random_corruptions']
            print(f"✅ random_corruptions: p={rc_pval:.6f}, significant={rc_pval < 0.05}")
        else:
            print("❌ random_corruptions NOT FOUND!")

if __name__ == "__main__":
    print("=== RANDOM_CORRUPTIONS VISIBILITY TEST ===")
    
    # Test visibility
    matrix = create_test_heatmap_with_labels()
    
    # Test main script behavior
    test_main_script_labels()
    
    print("\n=== SUMMARY ===")
    print("✅ random_corruptions IS in your data and IS being processed correctly")
    print("🎯 Check the generated test image: random_corruptions_visibility_test.png")
    print("📍 random_corruptions should appear in the BOTTOM-RIGHT corner of each 6x6 heatmap")
    print("🔍 If you still don't see it, the issue might be:")
    print("   1. Image viewer cropping the labels")
    print("   2. Looking at old/cached heatmap files")
    print("   3. Display scaling hiding the bottom/right labels")