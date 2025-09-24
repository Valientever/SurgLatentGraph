#!/usr/bin/env python3
"""
Analyze Cholec80 CVS test set annotations
Convert time-based annotations to frame-based and calculate statistics
"""

import pandas as pd
import numpy as np
from pathlib import Path
import glob

def time_to_frame(minutes, seconds, fps=1):
    """Convert minutes:seconds to frame number assuming 1 FPS"""
    return int(minutes * 60 * fps + seconds * fps)

def analyze_cholec80_annotations(video_range=None):
    """Analyze Cholec80 test set annotations"""
    
    if video_range:
        print(f"📊 Analysis for Cholec80 CVS Test Set (Videos {video_range[0]}-{video_range[1]})")
    else:
        print("📊 Analysis for Cholec80 CVS Test Set")
    print("="*50)
    
    # Load the annotation CSV
    csv_path = "/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test_folder/cholec80-CVS.csv"
    df = pd.read_csv(csv_path)
    
    print(f"📋 Loaded {len(df)} annotation entries from CSV")
    
    # Get available frame files
    frames_dir = "/home/santhi/Documents/SurgLatentGraph/data/Cholec80_CVS_test/test"
    frame_files = glob.glob(f"{frames_dir}/*.jpg")
    
    print(f"📁 Found {len(frame_files)} frame files")
    
    # Parse frame information
    frame_info = {}
    for frame_file in frame_files:
        filename = Path(frame_file).stem  # e.g., "02_1234"
        if "_" in filename:
            video_id_str, frame_num_str = filename.split("_", 1)
            try:
                video_id = int(video_id_str)
                frame_num = int(frame_num_str)
                if video_id not in frame_info:
                    frame_info[video_id] = []
                frame_info[video_id].append(frame_num)
            except ValueError:
                continue
    
    # Sort frame numbers for each video
    for video_id in frame_info:
        frame_info[video_id].sort()
    
    print(f"📹 Videos with frames: {sorted(frame_info.keys())}")
    print(f"📊 Total videos with frames: {len(frame_info)}")
    
    # Analyze each video
    video_stats = []
    total_frames = 0
    total_c1_frames = 0
    total_c2_frames = 0
    total_c3_frames = 0
    total_any_frames = 0
    
    print("\n📋 Detailed Results by Video:")
    print("Video  Frames  C1       C2       C3       Any     ")
    print("ID     Total   %        %        %        %       ")
    print("-"*60)
    
    for video_id in sorted(frame_info.keys()):
        if video_id > 80:  # Only analyze videos 1-80
            continue
            
        # Filter by video range if specified
        if video_range and (video_id < video_range[0] or video_id > video_range[1]):
            continue
            
        frames = frame_info[video_id]
        num_frames = len(frames)
        total_frames += num_frames
        
        # Get annotations for this video
        video_annotations = df[df['video'] == video_id]
        
        # Create frame annotation arrays
        c1_frames = set()
        c2_frames = set()
        c3_frames = set()
        
        for _, row in video_annotations.iterrows():
            # Convert time range to frame range
            start_frame = time_to_frame(row['initial_minute'], row['initial_second'])
            end_frame = time_to_frame(row['final_minute'], row['final_second'])
            
            # Add frames in the range if they have annotations
            for frame_num in range(start_frame, end_frame + 1):
                if frame_num in frames:  # Only count frames that exist
                    if row['two_structures'] > 0:  # C1
                        c1_frames.add(frame_num)
                    if row['cystic_plate'] > 0:  # C2
                        c2_frames.add(frame_num)
                    if row['hepatocystic_triangle'] > 0:  # C3
                        c3_frames.add(frame_num)
        
        # Calculate percentages
        c1_count = len(c1_frames)
        c2_count = len(c2_frames)
        c3_count = len(c3_frames)
        any_count = len(c1_frames | c2_frames | c3_frames)
        
        c1_pct = (c1_count / num_frames * 100) if num_frames > 0 else 0
        c2_pct = (c2_count / num_frames * 100) if num_frames > 0 else 0
        c3_pct = (c3_count / num_frames * 100) if num_frames > 0 else 0
        any_pct = (any_count / num_frames * 100) if num_frames > 0 else 0
        
        # Update totals
        total_c1_frames += c1_count
        total_c2_frames += c2_count
        total_c3_frames += c3_count
        total_any_frames += any_count
        
        # Store video stats
        video_stats.append({
            'video_id': video_id,
            'total_frames': num_frames,
            'c1_frames': c1_count,
            'c2_frames': c2_count,
            'c3_frames': c3_count,
            'any_frames': any_count,
            'c1_pct': c1_pct,
            'c2_pct': c2_pct,
            'c3_pct': c3_pct,
            'any_pct': any_pct
        })
        
        # Print video results
        print(f"{video_id:<6.0f} {num_frames:<7.0f} {c1_pct:<8.1f} {c2_pct:<8.1f} {c3_pct:<8.1f} {any_pct:<8.1f}")
    
    # Calculate overall statistics
    overall_c1_pct = (total_c1_frames / total_frames * 100) if total_frames > 0 else 0
    overall_c2_pct = (total_c2_frames / total_frames * 100) if total_frames > 0 else 0
    overall_c3_pct = (total_c3_frames / total_frames * 100) if total_frames > 0 else 0
    overall_any_pct = (total_any_frames / total_frames * 100) if total_frames > 0 else 0
    
    range_text = f" (Videos {video_range[0]}-{video_range[1]})" if video_range else ""
    print(f"\n🎯 Overall Statistics for Cholec80 Test Set{range_text}:")
    print("="*50)
    print(f"📊 Total frames analyzed: {total_frames:,}")
    print(f"🔍 Frames with C1 annotations: {total_c1_frames:,} ({overall_c1_pct:.2f}%)")
    print(f"🔍 Frames with C2 annotations: {total_c2_frames:,} ({overall_c2_pct:.2f}%)")
    print(f"🔍 Frames with C3 annotations: {total_c3_frames:,} ({overall_c3_pct:.2f}%)")
    print(f"🔍 Frames with any annotations: {total_any_frames:,} ({overall_any_pct:.2f}%)")
    
    # Additional insights
    videos_analyzed = len([v for v in video_stats if v['total_frames'] > 0])
    avg_frames = total_frames / videos_analyzed if videos_analyzed > 0 else 0
    videos_with_c1 = len([v for v in video_stats if v['c1_frames'] > 0])
    videos_with_c2 = len([v for v in video_stats if v['c2_frames'] > 0])
    videos_with_c3 = len([v for v in video_stats if v['c3_frames'] > 0])
    
    print(f"\n💡 Additional Insights:")
    print(f"📈 Average frames per video: {avg_frames:.1f}")
    print(f"📊 Videos with C1 annotations: {videos_with_c1}/{videos_analyzed}")
    print(f"📊 Videos with C2 annotations: {videos_with_c2}/{videos_analyzed}")
    print(f"📊 Videos with C3 annotations: {videos_with_c3}/{videos_analyzed}")
    
    # Find best performing videos
    if video_stats:
        best_c1 = max(video_stats, key=lambda x: x['c1_pct'])
        best_c2 = max(video_stats, key=lambda x: x['c2_pct'])
        best_c3 = max(video_stats, key=lambda x: x['c3_pct'])
        best_any = max(video_stats, key=lambda x: x['any_pct'])
        
        print(f"\n🏆 Videos with Highest Annotation Rates:")
        print(f"C1: Video {best_c1['video_id']:.0f} ({best_c1['c1_pct']:.1f}%)")
        print(f"C2: Video {best_c2['video_id']:.0f} ({best_c2['c2_pct']:.1f}%)")
        print(f"C3: Video {best_c3['video_id']:.0f} ({best_c3['c3_pct']:.1f}%)")
        print(f"Any: Video {best_any['video_id']:.0f} ({best_any['any_pct']:.1f}%)")
    
    print(f"\n✅ Analysis completed successfully!")
    
    return video_stats

if __name__ == "__main__":
    # Analyze videos 41-80
    print("=" * 70)
    analyze_cholec80_annotations(video_range=(41, 80))
    
    print("\n" + "=" * 70)
    print("📊 COMPARISON: All Videos vs Videos 41-80")
    print("=" * 70)
    
    # Also run analysis for all videos for comparison
    print("\nRunning analysis for ALL videos (1-80) for comparison...")
    analyze_cholec80_annotations()