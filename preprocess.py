import json
import os
from pathlib import Path

from PIL import Image, ImageDraw
from tqdm import tqdm

meta = json.load(open("metfaces-dataset.json"))
src = Path("images")
dst = Path("processed")
dst.mkdir(exist_ok=True)

for item in tqdm(meta):
    img_path = src / item["image_path"].split("/")[-1]
    img = Image.open(img_path).convert("RGB")
    cropped = img.resize((64, 64), Image.BICUBIC)
    out_path = dst / img_path.name
    cropped.save(out_path)
