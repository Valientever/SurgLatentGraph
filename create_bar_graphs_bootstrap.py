#!/usr/bin/env python3
"""
Create clear bar graphs showing:
1. Performance differences between clean and corruption-trained models
2. Error bars showing 95% confidence intervals from bootstrap
3. Statistical significance markers

Parses data from statistical_analysis_bootstrap.txt
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import re

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def parse_statistical_log(file_path):
    """
    Parse statistical_analysis_bootstrap.txt and extract comparison data.
    
    Returns:
        DataFrame with columns: corruption, metric, median, difference, ci_lower, ci_upper, 
                                p_value, significance
    """
    data_rows = []
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Extract alpha level
    alpha_match = re.search(r'Alpha\s*=\s*([\d.]+)', content)
    alpha = float(alpha_match.group(1)) if alpha_match else 0.05
    
    # Split by corruption sections
    corruption_sections = re.split(r'={20,}\s*\n\s*CORRUPTION:\s*(.+?)\s*\n\s*={20,}', content)
    
    print("📖 Parsing statistical log with confidence intervals...")
    
    # Process sections: [preamble, corruption1_name, corruption1_content, corruption2_name, corruption2_content, ...]
    for i in range(1, len(corruption_sections), 2):
        if i + 1 >= len(corruption_sections):
            break
            
        corruption = corruption_sections[i].strip()
        section_content = corruption_sections[i + 1]
        
        # Find the table in this section
        lines = section_content.strip().split('\n')
        
        # Look for lines that start with metric names (ds_ap_C1, ds_ap_C2, ds_ap_C3, ds_ap_mean)
        for line in lines:
            line = line.strip()
            if not line or line.startswith('metric') or line.startswith('Summary') or line.startswith('Total'):
                continue
            
            parts = line.split()
            # Expected format: metric pairs median train_condition test_condition difference ci_lower ci_upper wilcoxon_stat p-value significance
            if len(parts) >= 11 and parts[0].startswith('ds_ap_'):
                metric = parts[0]
                pairs = int(parts[1])
                median = float(parts[2])
                train_condition = parts[3]
                eval_condition = parts[4]
                difference = float(parts[5])
                ci_lower = float(parts[6])
                ci_upper = float(parts[7])
                wilcoxon_stat = float(parts[8])
                p_value = float(parts[9])
                significance = parts[10] == 'True'
                
                data_rows.append({
                    'corruption': corruption,
                    'metric': metric,
                    'median': median,
                    'difference': difference,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'p_value': p_value,
                    'significance': significance,
                    'alpha': alpha
                })
    
    df = pd.DataFrame(data_rows)
    print(f"✅ Extracted {len(df)} comparisons from statistical log")
    print(f"   Corruptions: {df['corruption'].unique().tolist()}")
    print(f"   Metrics: {df['metric'].unique().tolist()}")
    
    return df


def get_significance_marker(p_value):
    """Convert p-value to significance marker"""
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return ''


def create_grouped_bar_chart_with_error_bars(df, output_path='grouped_bar_chart.png'):
    """
    Create a grouped bar chart showing median differences across all metrics and corruptions,
    with error bars representing 95% confidence intervals and significance indicators.
    
    X-axis: Metric Type (ds_ap_C1, ds_ap_C2, ds_ap_C3, ds_ap_mean)
    Y-axis: Median Difference (Trained Model vs. Baseline)
    Groups: Different corruptions (color-coded)
    Error bars: 95% CI
    Asterisks: Statistical significance (p < 0.05)
    """
    # Define corruption order and colors
    corruption_order = ['gaussian_noise', 'motion_blur', 'defocus_blur',
                       'smoke_effect', 'uneven_illumination', 'random_corruptions']
    
    # Filter to only include corruptions that exist in data
    available_corruptions = [c for c in corruption_order if c in df['corruption'].unique()]
    
    # Define bright colors for each corruption
    colors = {
        'defocus_blur': '#FF6B6B',        # Bright Red
        'gaussian_noise': '#4ECDC4',      # Bright Cyan
        'motion_blur': '#95E1D3',         # Bright Mint Green
        'random_corruptions': '#FFD93D',  # Bright Yellow
        'smoke_effect': '#C44569',        # Bright Magenta/Pink
        'uneven_illumination': '#6BCB77'  # Bright Green
    }
    
    # Metrics order
    metrics = ['ds_ap_mean', 'ds_ap_C1', 'ds_ap_C2', 'ds_ap_C3']
    metric_labels = ['Mean AP', 'mAP_C1\n(Two structures)', 'mAP_C2\n(Hepatocystic-triangle\ndissection)', 
                     'mAP_C3\n(Cystic plate)']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(18, 10))
    
    # Set up bar positions
    x = np.arange(len(metrics))
    width = 0.13  # Width of each bar
    n_corruptions = len(available_corruptions)
    
    # Calculate offset for each corruption
    offsets = np.linspace(-(n_corruptions-1)*width/2, (n_corruptions-1)*width/2, n_corruptions)
    
    # Plot bars for each corruption
    for idx, corruption in enumerate(available_corruptions):
        corruption_data = df[df['corruption'] == corruption]
        
        differences = []
        errors_lower = []
        errors_upper = []
        p_values = []
        
        for metric in metrics:
            metric_data = corruption_data[corruption_data['metric'] == metric]
            if not metric_data.empty:
                row = metric_data.iloc[0]
                differences.append(row['difference'])
                # Calculate error bar distances from median difference
                # Handle edge case where bootstrap CI bounds may not perfectly contain the median
                err_lower = row['difference'] - row['ci_lower']
                err_upper = row['ci_upper'] - row['difference']
                
                # Ensure error bars are non-negative
                # This can happen with bootstrap when median falls outside percentile CI
                err_lower = max(0, err_lower)
                err_upper = max(0, err_upper)
                
                if err_lower == 0 or err_upper == 0:
                    print(f"⚠️  Note: Adjusted error bar for {corruption}/{metric} " +
                          f"(diff={row['difference']:.4f}, CI=[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}])")
                
                errors_lower.append(err_lower)
                errors_upper.append(err_upper)
                p_values.append(row['p_value'])
            else:
                differences.append(0)
                errors_lower.append(0)
                errors_upper.append(0)
                p_values.append(1.0)
        
        # Combine lower and upper errors for error bars
        errors = [errors_lower, errors_upper]
        
        # Create bars
        corruption_label = corruption.replace('_', ' ').title()
        bars = ax.bar(x + offsets[idx], differences, width, 
                     label=corruption_label,
                     color=colors.get(corruption, '#95a5a6'),
                     alpha=0.85,
                     edgecolor='black',
                     linewidth=0.8,
                     yerr=errors,
                     capsize=3,
                     error_kw={'linewidth': 1.5, 'ecolor': 'black', 'alpha': 0.7})
        
        # Add difference values and significance markers
        for i, (bar, p_val, diff) in enumerate(zip(bars, p_values, differences)):
            error_top = diff + errors_upper[i]
            error_bottom = diff - errors_lower[i]
            sig_marker = get_significance_marker(p_val)
            
            if diff > 0:
                # For positive bars, place value on top of error bar
                value_y = error_top + 0.015
                value_va = 'bottom'
            else:
                # For negative bars, place value below error bar
                value_y = error_bottom - 0.015
                value_va = 'top'
            
            # Add the difference value
            ax.text(bar.get_x() + bar.get_width()/2, value_y,
                   f'{diff:.3f}',
                   ha='center', va=value_va,
                   fontsize=11, fontweight='bold',
                   color='black')
            
            # Add significance marker above/below the value
            if sig_marker:
                if diff > 0:
                    sig_y = error_top + 0.04
                    sig_va = 'bottom'
                else:
                    sig_y = error_bottom - 0.04
                    sig_va = 'top'
                
                ax.text(bar.get_x() + bar.get_width()/2, sig_y,
                       sig_marker,
                       ha='center', va=sig_va,
                       fontsize=14, fontweight='bold',
                       color='red')
    
    # Customize plot
    ax.set_xlabel('Metric Type', fontsize=16, fontweight='bold', labelpad=10)
    ax.set_ylabel('Median Difference in AP (Corruption-Trained − Clean-Trained)', 
                  fontsize=16, fontweight='bold')
    ax.set_title('Performance Improvement with Corruption-Specific Training\n' +
                #  '(Testing on Corrupted Data: Corruption-Trained vs. Clean-Trained Models)',
                #  '(Internal_validation)',
                 '(External_validation)',
                 fontsize=18, fontweight='bold', pad=110)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=13, ha='center')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.3)
    
    # Move legend to top in a single row
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.26), 
             fontsize=13, ncol=6, framealpha=0.95, borderaxespad=0,
             columnspacing=1.2, handlelength=1.5)
    
    # Set y-axis range for better visibility of small differences
    ax.set_ylim(-0.1, 0.35)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add footnote for significance
    fig.text(0.5, 0.01, 
             '* p<0.05, ** p<0.01, *** p<0.001 (Wilcoxon signed-rank test, paired differences)\n' +
             'Error bars represent 95% confidence intervals (10,000 bootstrap iterations)',
             ha='center', fontsize=11, style='italic')
    
    plt.tight_layout(rect=[0, 0.04, 1, 0.88])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved grouped bar chart: {output_path}")
    plt.close()


def create_per_metric_comparison(df, output_path='per_metric_comparison.png'):
    """
    Create a 2x2 panel showing each metric separately
    """
    metrics = ['ds_ap_mean', 'ds_ap_C1', 'ds_ap_C2', 'ds_ap_C3']
    metric_titles = ['Mean Average Precision', 'mAP_C1: Two structures', 'mAP_C2: Hepatocystic-triangle dissection', 
                     'mAP_C3: Cystic plate']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Define corruption order (same as other visualizations)
    corruption_order = ['gaussian_noise', 'motion_blur', 'defocus_blur',
                       'smoke_effect', 'uneven_illumination', 'random_corruptions']
    
    # Define colors
    colors = {
        'defocus_blur': '#FF6B6B',
        'gaussian_noise': '#4ECDC4',
        'motion_blur': '#95E1D3',
        'random_corruptions': '#FFD93D',
        'smoke_effect': '#C44569',
        'uneven_illumination': '#6BCB77'
    }
    
    for idx, (metric, title) in enumerate(zip(metrics, metric_titles)):
        ax = axes[idx]
        metric_data = df[df['metric'] == metric].copy()
        
        # Use consistent corruption order instead of sorting by difference
        # Filter to only include corruptions that exist in data
        available_corruptions = [c for c in corruption_order if c in metric_data['corruption'].values]
        
        differences = []
        ci_lower_list = []
        ci_upper_list = []
        p_values = []
        
        for corruption in available_corruptions:
            row = metric_data[metric_data['corruption'] == corruption].iloc[0]
            differences.append(row['difference'])
            ci_lower_list.append(row['ci_lower'])
            ci_upper_list.append(row['ci_upper'])
            p_values.append(row['p_value'])
        
        corruptions = available_corruptions
        corruption_labels = [c.replace('_', ' ').title() for c in corruptions]
        
        # Calculate error bars
        errors_lower = [diff - lower for diff, lower in zip(differences, ci_lower_list)]
        errors_upper = [upper - diff for diff, upper in zip(differences, ci_upper_list)]
        errors = [errors_lower, errors_upper]
        
        x = np.arange(len(corruptions))
        bar_colors = [colors.get(c, '#95a5a6') for c in corruptions]
        
        bars = ax.bar(x, differences, 
                     color=bar_colors,
                     alpha=0.85,
                     edgecolor='black',
                     linewidth=1.0,
                     yerr=errors,
                     capsize=4,
                     error_kw={'linewidth': 1.5, 'ecolor': 'black', 'alpha': 0.7})
        
        # Add value labels and significance markers
        for i, (bar, p_val, diff, err_upper) in enumerate(zip(bars, p_values, differences, errors_upper)):
            error_top = diff + err_upper
            sig_marker = get_significance_marker(p_val)
            
            # Add the difference value
            value_y = error_top + 0.01 if diff > 0 else diff - 0.01
            value_va = 'bottom' if diff > 0 else 'top'
            
            ax.text(bar.get_x() + bar.get_width()/2, value_y,
                   f'{diff:.4f}',
                   ha='center', va=value_va,
                   fontsize=11, fontweight='bold',
                   color='black')
            
            # Add significance marker
            if sig_marker:
                sig_y = error_top + 0.03 if diff > 0 else diff - 0.03
                ax.text(bar.get_x() + bar.get_width()/2, sig_y,
                       sig_marker,
                       ha='center', va=value_va,
                       fontsize=14, fontweight='bold',
                       color='red')
        
        ax.set_xlabel('Corruption Type', fontsize=13, fontweight='bold')
        ax.set_ylabel('Median Difference (AP)', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(corruption_labels, rotation=45, ha='right', fontsize=12)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.0, alpha=0.5)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    fig.suptitle('Performance Improvement per Metric Across Corruption Types\n' +
                 '(Corruption-Trained vs. Clean-Trained Models)',
                fontsize=18, fontweight='bold', y=0.995)
    fig.text(0.5, 0.01, 
             '* p<0.05, ** p<0.01, *** p<0.001 | Error bars: 95% CI (10,000 bootstrap iterations)',
            ha='center', fontsize=11, style='italic')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.99])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved per-metric comparison: {output_path}")
    plt.close()


def create_heatmap_with_values(df, output_path='heatmap_differences.png'):
    """
    Create a heatmap showing performance differences
    """
    # Pivot data to create matrix - using same order as grouped chart
    corruptions = ['gaussian_noise', 'motion_blur', 'defocus_blur',
                   'smoke_effect', 'uneven_illumination', 'random_corruptions']
    metrics = ['ds_ap_mean', 'ds_ap_C1', 'ds_ap_C2', 'ds_ap_C3']
    
    # Create matrix of differences
    diff_matrix = []
    annot_matrix = []
    
    for corruption in corruptions:
        if corruption not in df['corruption'].unique():
            continue
            
        row_diffs = []
        row_annots = []
        for metric in metrics:
            metric_data = df[(df['corruption'] == corruption) & (df['metric'] == metric)]
            if not metric_data.empty:
                row = metric_data.iloc[0]
                diff = row['difference']
                p_val = row['p_value']
                sig = get_significance_marker(p_val)
                
                row_diffs.append(diff)
                row_annots.append(f'{diff:.4f}\n{sig}' if sig else f'{diff:.4f}')
            else:
                row_diffs.append(0)
                row_annots.append('0.0000')
        
        diff_matrix.append(row_diffs)
        annot_matrix.append(row_annots)
    
    # Filter corruptions that exist
    available_corruptions = [c for c in corruptions if c in df['corruption'].unique()]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create heatmap
    im = ax.imshow(diff_matrix, cmap='RdYlGn', aspect='auto', 
                   vmin=-0.1, vmax=0.3, alpha=0.8)
    
    # Set ticks
    metric_labels = ['Mean AP', 'mAP_C1\n(Two structures)', 'mAP_C2\n(Hepatocystic-triangle\ndissection)', 'mAP_C3\n(Cystic plate)']
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(available_corruptions)))
    ax.set_xticklabels(metric_labels, fontsize=13, fontweight='bold')
    ax.set_yticklabels([c.replace('_', ' ').title() for c in available_corruptions], 
                       fontsize=13, fontweight='bold')
    
    # Add annotations
    for i in range(len(available_corruptions)):
        for j in range(len(metrics)):
            text = ax.text(j, i, annot_matrix[i][j],
                          ha="center", va="center", color="black",
                          fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Performance Difference (AP)', rotation=270, labelpad=25, 
                   fontsize=14, fontweight='bold')
    
    ax.set_title('Performance Change with Corruption Training\n' +
                 '(Green = Improvement, Red = Degradation)',
                fontsize=16, fontweight='bold', pad=20)
    
    fig.text(0.5, 0.02, '* p<0.05, ** p<0.01, *** p<0.001',
            ha='center', fontsize=12, style='italic')
    
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved heatmap: {output_path}")
    plt.close()


# Main execution
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate bar graphs with error bars from statistical_analysis_bootstrap.txt'
    )
    parser.add_argument('--input', '-i', 
                       default='metrics_endo_1/statistical_analysis_bootstrap.txt',
                       help='Path to statistical_analysis_bootstrap.txt file')
    parser.add_argument('--output_dir', '-o',
                       default='metrics_endo_1/bootstrap_graphs',
                       help='Output directory for graphs')
    
    args = parser.parse_args()
    
    # Setup paths
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🎨 Generating bar graphs with error bars and significance indicators...")
    print("=" * 80)
    print(f"📂 Input file: {input_path}")
    print(f"📂 Output directory: {output_dir}")
    print("=" * 80)
    
    # Parse the statistical log file
    df = parse_statistical_log(input_path)
    
    if df.empty:
        print("❌ No data extracted from log file. Please check the file format.")
        exit(1)
    
    # Create visualizations
    print("\n📊 Creating grouped bar chart with error bars...")
    create_grouped_bar_chart_with_error_bars(df, 
        output_path=str(output_dir / 'grouped_bar_chart_with_ci.png'))
    
    print("\n📊 Creating per-metric comparison panels...")
    create_per_metric_comparison(df, 
        output_path=str(output_dir / 'per_metric_comparison.png'))
    
    print("\n📊 Creating heatmap...")
    create_heatmap_with_values(df, 
        output_path=str(output_dir / 'heatmap_differences.png'))
    
    print("\n" + "=" * 80)
    print(f"✅ All graphs saved to: {output_dir}")
    print("\nGenerated files:")
    print("  📊 grouped_bar_chart_with_ci.png - Main grouped visualization with error bars")
    print("  📊 per_metric_comparison.png - 2x2 panel comparing each metric")
    print("  📊 heatmap_differences.png - Heatmap showing all differences")
    print("\n" + "=" * 80)
