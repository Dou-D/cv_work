"""Write source-image checks and matched contact sheets for visual inspection."""
import hashlib

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from algorithms import uint8
from dataset import DATA, EXPERIMENTS, read_image, read_manifest


def main():
    manifest = read_manifest()
    records = []
    for (dataset, split), group in manifest.groupby(["dataset", "split"]):
        cells = []
        for row in group.itertuples():
            record = dict(dataset=dataset, sample_id=row.sample_id, split=split, status="", reference_status="")
            cells.append(Image.new("RGB", (242, 104), "#f4f4f4"))
            cell = cells[-1]
            for i, field in enumerate(("filename", "reference_path")):
                path = getattr(row, field)
                if not path:
                    continue
                try:
                    image, orig = read_image(DATA / path, row.rotation_ccw)
                    if i == 0:
                        record.update(original_width=orig[0], original_height=orig[1], width=image.shape[1],
                                      height=image.shape[0], sha256=hashlib.sha256((DATA / path).read_bytes()).hexdigest(),
                                      dark_fraction=float((image.max(axis=2) <= 1/255).mean()),
                                      white_fraction=float((image.min(axis=2) >= 254/255).mean()), status="ok")
                    else:
                        record["reference_status"] = "尺寸一致" if orig == (record.get("original_width"), record.get("original_height")) else "复核尺寸"
                    preview = Image.fromarray(uint8(image))
                    if i == 0 and dataset == "LOL":
                        preview = ImageOps.autocontrast(preview)
                    preview.thumbnail((120, 80))
                    cell.paste(preview, (i*121, 0))
                except Exception as exc:
                    record["reference_status" if i else "status"] = str(exc)
            ImageDraw.Draw(cell).text((4, 83), str(row.sample_id), fill="black")
            records.append(record)
        for offset in range(0, len(cells), 30):
            chunk = cells[offset:offset+30]
            sheet = Image.new("RGB", (242*5, 104*((len(chunk)+4)//5)), "white")
            for i, cell in enumerate(chunk):
                sheet.paste(cell, ((i % 5)*242, (i//5)*104))
            sheet.save(EXPERIMENTS / f"pairs_{dataset}_{split}_{offset//30+1}.jpg", quality=90)
    result = pd.DataFrame(records)
    result["duplicate_input"] = result.sha256.notna() & result.sha256.duplicated(keep=False)
    result.to_csv(EXPERIMENTS / "data_review.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
