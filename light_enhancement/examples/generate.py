"""Generate a reproducible exposure pair for interface tests, independent of LOL."""
from pathlib import Path

import numpy as np
from PIL import Image

dest = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)
y, x = np.mgrid[0:320, 0:480]
texture = 0.025 * rng.standard_normal(x.shape) + 0.035 * np.sin(x * 0.45)
background = 0.22 + 0.50 * x / 480 + texture
rgb = np.stack([background * 0.85, background, background * 1.08], axis=-1)
for cx, cy, radius, color in [(150, 190, 88, [0.76, 0.31, 0.21]), (320, 110, 62, [0.22, 0.62, 0.55])]:
    disk = (x - cx)**2 + (y - cy)**2 < radius**2
    shade = np.clip(0.92 - 0.22*(x-cx)/radius - 0.16*(y-cy)/radius + texture, 0, 1.3)
    rgb[disk] = shade[disk, None] * np.array(color)
rgb = rgb.clip(0, 1)
for name, image in [("reference", rgb), ("low", 0.40 * rgb**1.7)]:
    Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(dest / (name + ".png"))
