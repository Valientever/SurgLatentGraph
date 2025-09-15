import json
import os

json_path = "/workspace/data/Cholec80_CVS_test/test/annotation_ds_coco.json"
images_root = "/workspace/data/Cholec80_CVS_test/test"

with open(json_path, "r") as f:
    data = json.load(f)

images = data["images"]
print(f"Original images: {len(images)}")

filtered_images = []
for img in images:
    img_path = os.path.join(images_root, img["file_name"])
    if os.path.exists(img_path):
        filtered_images.append(img)

print(f"Images after filtering: {len(filtered_images)}")
data["images"] = filtered_images

with open(json_path, "w") as f:
    json.dump(data, f, indent=2)

print("Cleaned annotation file saved.")
