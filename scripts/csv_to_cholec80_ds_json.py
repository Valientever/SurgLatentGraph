import pandas as pd
import json
import os

# Input CSV and output JSON paths
csv_path = "/workspace/data/Cholec80/cholec80_CVS.csv"
output_json = "/workspace/data/Cholec80_CVS_test/test/annotation_ds_coco_2.json"

# Default image size (update if you know the real size)
DEFAULT_HEIGHT = 854
DEFAULT_WIDTH = 480

def make_file_name(video, frame=None):
    # If you have frame info, use it; else just video
    if frame is not None:
        return f"{video}_{frame}.jpg"
    else:
        return f"{video}.jpg"

def pad2(n):
    return str(n).zfill(2)

def pad8(n):
    return str(n).zfill(8)

def main():
    FPS = 1  # Change if your frames are not 1 fps
    df = pd.read_csv(csv_path)
    images = []
    img_id = 1
    for idx, row in df.iterrows():
        video_id = int(row['video'])
        video_folder = pad2(video_id)
        # Compute start and end frame indices
        start_frame = int(row['initial_minute']) * 60 * FPS + int(row['initial_second']) * FPS
        end_frame = int(row['final_minute']) * 60 * FPS + int(row['final_second']) * FPS
        # If end_frame < start_frame, skip (or handle as needed)
        if end_frame < start_frame:
            continue
        for frame_idx in range(start_frame, end_frame + 1):
            file_name = f"{video_folder}/{pad8(frame_idx)}.jpg"
            ds = [
                float(row.get('two_structures', 0)),
                float(row.get('cystic_plate', 0)),
                float(row.get('hepatocystic_triangle', 0)),
            ]
            image_entry = {
                "file_name": file_name,
                "height": DEFAULT_HEIGHT,
                "width": DEFAULT_WIDTH,
                "id": img_id,
                "is_det_keyframe": False,
                "ds": ds,
                "video_id": video_id,
                "frame_id": frame_idx,
                "is_ds_keyframe": True
            }
            images.append(image_entry)
            img_id += 1
    out_dict = {"images": images}
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(out_dict, f, indent=2)
    print(f"Wrote: {output_json}")

if __name__ == "__main__":
    main()
