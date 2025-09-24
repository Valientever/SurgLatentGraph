#!/usr/bin/env python3
"""
Script to analyze frame annotations for videos 162-201 in the endoscapes dataset.
Calculates percentage of frames containing C1, C2, C3 annotations.
"""

import pandas as pd
import numpy as np

def analyze_video_annotations(csv_file_path):
    """
    Analyze the CSV file to find percentage of frames with C1, C2, C3 annotations
    for videos 162-201.
    """
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Filter for videos 162-201
    target_videos = df[df['vid'].between(162, 201)]
    
    if len(target_videos) == 0:
        print("❌ No data found for videos 162-201")
        print(f"Available video IDs: {sorted(df['vid'].unique())}")
        return
    
    print(f"📊 Analysis for Videos 162-201")
    print(f"=" * 50)
    
    # Get unique videos in the target range
    unique_videos = sorted(target_videos['vid'].unique())
    print(f"📹 Videos found in range 162-201: {unique_videos}")
    print(f"📊 Total videos analyzed: {len(unique_videos)}")
    
    # Calculate statistics for each video
    video_stats = []
    
    for vid in unique_videos:
        video_data = target_videos[target_videos['vid'] == vid]
        total_frames = len(video_data)
        
        # Count frames with C1, C2, C3 annotations (> 0.0)
        c1_frames = len(video_data[video_data['C1'] > 0.0])
        c2_frames = len(video_data[video_data['C2'] > 0.0])
        c3_frames = len(video_data[video_data['C3'] > 0.0])
        
        # Calculate percentages
        c1_percent = (c1_frames / total_frames) * 100 if total_frames > 0 else 0
        c2_percent = (c2_frames / total_frames) * 100 if total_frames > 0 else 0
        c3_percent = (c3_frames / total_frames) * 100 if total_frames > 0 else 0
        
        # Count frames with any annotation
        any_annotation = len(video_data[(video_data['C1'] > 0.0) | 
                                       (video_data['C2'] > 0.0) | 
                                       (video_data['C3'] > 0.0)])
        any_percent = (any_annotation / total_frames) * 100 if total_frames > 0 else 0
        
        video_stats.append({
            'video': vid,
            'total_frames': total_frames,
            'c1_frames': c1_frames,
            'c2_frames': c2_frames,
            'c3_frames': c3_frames,
            'any_annotation': any_annotation,
            'c1_percent': c1_percent,
            'c2_percent': c2_percent,
            'c3_percent': c3_percent,
            'any_percent': any_percent
        })
    
    # Convert to DataFrame for easier analysis
    stats_df = pd.DataFrame(video_stats)
    
    # Print detailed results for each video
    print(f"\n📋 Detailed Results by Video:")
    print(f"{'Video':<6} {'Frames':<7} {'C1':<8} {'C2':<8} {'C3':<8} {'Any':<8}")
    print(f"{'ID':<6} {'Total':<7} {'%':<8} {'%':<8} {'%':<8} {'%':<8}")
    print("-" * 60)
    
    for _, row in stats_df.iterrows():
        print(f"{row['video']:<6} {row['total_frames']:<7} "
              f"{row['c1_percent']:<8.1f} {row['c2_percent']:<8.1f} "
              f"{row['c3_percent']:<8.1f} {row['any_percent']:<8.1f}")
    
    # Calculate overall statistics
    total_frames_all = stats_df['total_frames'].sum()
    total_c1_frames = stats_df['c1_frames'].sum()
    total_c2_frames = stats_df['c2_frames'].sum()
    total_c3_frames = stats_df['c3_frames'].sum()
    total_any_annotation = stats_df['any_annotation'].sum()
    
    overall_c1_percent = (total_c1_frames / total_frames_all) * 100
    overall_c2_percent = (total_c2_frames / total_frames_all) * 100
    overall_c3_percent = (total_c3_frames / total_frames_all) * 100
    overall_any_percent = (total_any_annotation / total_frames_all) * 100
    
    print(f"\n🎯 Overall Statistics for Videos 162-201:")
    print(f"=" * 50)
    print(f"📊 Total frames analyzed: {total_frames_all:,}")
    print(f"🔍 Frames with C1 annotations: {total_c1_frames:,} ({overall_c1_percent:.2f}%)")
    print(f"🔍 Frames with C2 annotations: {total_c2_frames:,} ({overall_c2_percent:.2f}%)")
    print(f"🔍 Frames with C3 annotations: {total_c3_frames:,} ({overall_c3_percent:.2f}%)")
    print(f"🔍 Frames with any annotations: {total_any_annotation:,} ({overall_any_percent:.2f}%)")
    
    # Additional insights
    print(f"\n💡 Additional Insights:")
    print(f"📈 Average frames per video: {stats_df['total_frames'].mean():.1f}")
    print(f"📊 Videos with C1 annotations: {len(stats_df[stats_df['c1_frames'] > 0])}/{len(stats_df)}")
    print(f"📊 Videos with C2 annotations: {len(stats_df[stats_df['c2_frames'] > 0])}/{len(stats_df)}")
    print(f"📊 Videos with C3 annotations: {len(stats_df[stats_df['c3_frames'] > 0])}/{len(stats_df)}")
    
    # Find videos with highest annotation percentages
    if len(stats_df) > 0:
        max_c1_video = stats_df.loc[stats_df['c1_percent'].idxmax()]
        max_c2_video = stats_df.loc[stats_df['c2_percent'].idxmax()]
        max_c3_video = stats_df.loc[stats_df['c3_percent'].idxmax()]
        max_any_video = stats_df.loc[stats_df['any_percent'].idxmax()]
        
        print(f"\n🏆 Videos with Highest Annotation Rates:")
        print(f"C1: Video {max_c1_video['video']} ({max_c1_video['c1_percent']:.1f}%)")
        print(f"C2: Video {max_c2_video['video']} ({max_c2_video['c2_percent']:.1f}%)")
        print(f"C3: Video {max_c3_video['video']} ({max_c3_video['c3_percent']:.1f}%)")
        print(f"Any: Video {max_any_video['video']} ({max_any_video['any_percent']:.1f}%)")
    
    return stats_df

def main():
    csv_file = "/home/santhi/Documents/SurgLatentGraph/data/mmdet_datasets/endoscapes/all_metadata.csv"
    
    try:
        result = analyze_video_annotations(csv_file)
        if result is not None:
            print(f"\n✅ Analysis completed successfully!")
        else:
            print(f"\n❌ Analysis failed - no data found for target videos")
    except FileNotFoundError:
        print(f"❌ Error: Could not find CSV file at {csv_file}")
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")

if __name__ == "__main__":
    main()