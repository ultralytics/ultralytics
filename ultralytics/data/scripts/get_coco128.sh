#!/bin/bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Download COCO128 dataset https://www.kaggle.com/ultralytics/coco128 (first 128 images from COCO train2017)
# Example usage: bash ultralytics/data/scripts/get_coco128.sh
# parent
# ├── ultralytics
# └── datasets
#     └── coco128  ← downloads here

# Download/unzip images and labels
d='../datasets' # unzip directory
url=https://github.com/ultralytics/assets/releases/download/v0.0.0/
f='coco128.zip' # or 'coco128-segments.zip', 7 MB
echo 'Downloading' "$url$f" '...'
curl -fL "$url$f" -o "$f" -# && mkdir -p "$d" && unzip -q "$f" -d "$d" && rm "$f" &

wait # finish background tasks
