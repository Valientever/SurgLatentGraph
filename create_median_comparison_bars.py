#!/usr/bin/env python3
"""
Create bar graphs comparing median scores: clean-trained vs corruption-trained.
Generates individual bar charts for each corruption type and each metric.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import re
import argparse

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def parse_statistical_log(file_path):
    """
    Parse statistical_analysis_bootstrap_with_clean.txt and extract comparison data.
    
    Returns:
        DataFrame with columns: corruption, metric, median_clean, median_trained, 
                                p_value, significance
    """
    data_rows = []
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Split by corruption sections
    corruption_sections = re.split(r'={4,}\s*CORRUPTION:\s*(.+?)\s*={4,}', content)
    
    print("📖 Parsing statistical log...")
    
    # Process pairs: (corruption_name, section_content)
    for i in range(1, len(corruption_sections), 2):
        corruption = corruption_sections[i].strip()
        section_content = corruption_sections[i + 1]
        
        # Split into lines and find data lines
        lines = section_content.strip().split('\n')
        
        for line in lines:
            line = line.strip()
            # Skip headers, empty lines, and summary lines
            if not line or 'metric' in line.lower() or 'Summary' in line or 'Total' in line or 'Significant' in line or 'CIs' in line:
                continue
            
            # Parse data lines using multiple spaces as delimiter
            parts = re.split(r'\s{2,}', line)
            
            if len(parts) >= 12:
                try:
                    metric = parts[0].strip()
                    median_clean = float(parts[2].strip())
                    median_trained = float(parts[3].strip())
                    p_value = float(parts[10].strip())
                    significance = parts[11].strip() == 'True'
                    
                    data_rows.append({
                        'corruption': corruption,
                        'metric': metric,
                        'median_clean': median_clean,
                        'median_trained': median_trained,
                        'p_value': p_value,
                        'significance': significance
                    })
                except (ValueError, IndexError) as e:
                    continue
    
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
        return 'ns'


def create_corruption_comparison_bars(df, corruption, output_dir):
    """
    Create bar chart comparing clean vs trained for a specific corruption across all metrics.
    """
    corruption_data = df[df['corruption'] == corruption]
    
    if corruption_data.empty:
        return
    
    metrics = corruption_data['metric'].tolist()
    clean_values = corruption_data['median_clean'].tolist()
    trained_values = corruption_data['median_trained'].tolist()
    p_values = corruption_data['p_value'].tolist()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    # Create bars
    bars1 = ax.bar(x - width/2, clean_values, width, label='Clean-Trained',
                   color='#3498db', alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = ax.bar(x + width/2, trained_values, width, label='Corruption-Trained',
                   color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add significance markers
    max_height = max(max(clean_values), max(trained_values))
    for i, p_val in enumerate(p_values):
        sig = get_significance_marker(p_val)
        if sig != 'ns':
            y_pos = max(clean_values[i], trained_values[i]) + max_height * 0.05
            ax.text(i, y_pos, sig, ha='center', va='bottom',
                   fontsize=14, fontweight='bold', color='green')
    
    # Customize plot
    ax.set_xlabel('Metric', fontsize=13, fontweight='bold')
    ax.set_ylabel('Median Score', fontsize=13, fontweight='bold')
    ax.set_title(f'Performance Comparison: {corruption.replace("_", " ").title()}\n' +
                 'Clean-Trained vs Corruption-Trained',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max_height * 1.15)
    
    # Add footnote
    fig.text(0.5, 0.02,
             '* p<0.05, ** p<0.01, *** p<0.001, ns = not significant',
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    
    # Save figure
    output_path = output_dir / f'median_comparison_{corruption}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def create_metric_comparison_bars(df, metric, output_dir):
    """
    Create bar chart comparing clean vs trained for a specific metric across all corruptions.
    """
    metric_data = df[df['metric'] == metric]
    
    if metric_data.empty:
        return
    
    corruptions = metric_data['corruption'].tolist()
    corruption_labels = [c.replace('_', ' ').title() for c in corruptions]
    clean_values = metric_data['median_clean'].tolist()
    trained_values = metric_data['median_trained'].tolist()
    p_values = metric_data['p_value'].tolist()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(corruptions))
    width = 0.35
    
    # Create bars
    bars1 = ax.bar(x - width/2, clean_values, width, label='Clean-Trained',
                   color='#3498db', alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = ax.bar(x + width/2, trained_values, width, label='Corruption-Trained',
                   color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Add significance markers
    max_height = max(max(clean_values), max(trained_values))
    for i, p_val in enumerate(p_values):
        sig = get_significance_marker(p_val)
        if sig != 'ns':
            y_pos = max(clean_values[i], trained_values[i]) + max_height * 0.05
            ax.text(i, y_pos, sig, ha='center', va='bottom',
                   fontsize=14, fontweight='bold', color='green')
    
    # Customize plot
    ax.set_xlabel('Corruption Type', fontsize=13, fontweight='bold')
    ax.set_ylabel('Median Score', fontsize=13, fontweight='bold')
    ax.set_title(f'Performance Comparison: {metric}\n' +
                 'Clean-Trained vs Corruption-Trained',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(corruption_labels, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max_height * 1.15)
    
    # Add footnote
    fig.text(0.5, 0.02,
             '* p<0.05, ** p<0.01, *** p<0.001, ns = not significant',
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    
    # Save figure
    output_path = output_dir / f'median_comparison_metric_{metric}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Generate median comparison bar graphs'
    )
    parser.add_argument('--input', '-i',
                       required=True,
                       help='Path to statistical_analysis_bootstrap_with_clean.txt file')
    parser.add_argument('--output_dir', '-o',
                       required=True,
                       help='Output directory for graphs')
    
    args = parser.parse_args()
    
    # Setup paths
    input_path = Path(args.input)
    output_dir = Path(args.output_dir) / 'median_comparison_bars'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🎨 Generating median comparison bar graphs...")
    print("=" * 80)
    print(f"📂 Input file: {input_path}")
    print(f"📂 Output directory: {output_dir}")
    print("=" * 80)
    
    # Parse the statistical log file
    df = parse_statistical_log(input_path)
    
    print("\n📊 Creating corruption-specific comparison charts...")
    # Create bar chart for each corruption
    for corruption in df['corruption'].unique():
        create_corruption_comparison_bars(df, corruption, output_dir)
    
    print("\n📊 Creating metric-specific comparison charts...")
    # Create bar chart for each metric
    for metric in df['metric'].unique():
        create_metric_comparison_bars(df, metric, output_dir)
    
    print("\n" + "=" * 80)
    print(f"✅ All graphs saved to: {output_dir}")
    print(f"   Generated {len(df['corruption'].unique())} corruption-specific charts")
    print(f"   Generated {len(df['metric'].unique())} metric-specific charts")
    print("=" * 80)


if __name__ == '__main__':
    main()
