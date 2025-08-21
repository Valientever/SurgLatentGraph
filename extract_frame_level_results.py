import argparse
import os
import pandas as pd
import mmcv
import json

def main():
    parser = argparse.ArgumentParser(description="Extract frame-level results from MMDetection test output")
    parser.add_argument('--results_file', required=True, help='Path to MMDetection results file (.pkl or .json)')
    parser.add_argument('--ground_truth_file', required=True, help='Path to ground truth annotation file (COCO .json or similar)')
    parser.add_argument('--output_csv', required=True, help='Output CSV file for frame-level results', default = "results/frame_wis_analysis.csv")
    args = parser.parse_args()

    # Load MMDetection results
    if args.results_file.endswith('.pkl'):
        results = mmcv.load(args.results_file)
    elif args.results_file.endswith('.json'):
        with open(args.results_file, 'r') as f:
            results = json.load(f)
    else:
        raise ValueError("Unsupported results file format. Use .pkl or .json")

    # Load ground truth (COCO format assumed)
    with open(args.ground_truth_file, 'r') as f:
        gt_data = json.load(f)
    gt_images = {img['id']: img for img in gt_data['images']}
    gt_annotations = {ann['image_id']: ann for ann in gt_data['annotations']}

    frame_results = []
    for idx, result in enumerate(results):
        # Get image info
        img_info = gt_images.get(idx+1)  # COCO image IDs usually start at 1
        if img_info is None:
            continue
        frame_id = img_info['file_name']
        gt_ann = gt_annotations.get(img_info['id'], {})
        gt_label = gt_ann.get('category_id', None)

        # Get predicted label (highest scoring detection)
        pred_label = None
        max_score = 0
        for cls_idx, dets in enumerate(result):
            if len(dets) > 0:
                score = dets[0][4]  # score of the first detection
                if score > max_score:
                    max_score = score
                    pred_label = cls_idx + 1  # category_id (may need to adjust for your dataset)

        correct = int(pred_label == gt_label)
        frame_results.append({
            'frame_id': frame_id,
            'gt_label': gt_label,
            'pred_label': pred_label,
            'correct': correct
        })

    df = pd.DataFrame(frame_results)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved frame-level results to {args.output_csv}")

if __name__ == '__main__':
    main()