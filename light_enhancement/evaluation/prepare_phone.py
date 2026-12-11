"""Reproduce the curated split from the original phone export and reviewed labels."""
import hashlib
import random
import shutil
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from dataset import DATA, FIELDS, ROOT, SCENES, read_image


def tune_groups(samples):
    # One group may span multiple scene labels. Allocate it in a single step.
    remaining = Counter({scene: round(count / 5) for scene, count in Counter(samples.scene).items()})
    groups = list(samples.groupby("group_id", sort=True))
    random.Random(2026).shuffle(groups)
    selected = set()
    for group_id, group in groups:
        counts = Counter(group.scene)
        if counts <= remaining:
            remaining.subtract(counts)
            selected.add(group_id)
    return selected


def main():
    review = pd.read_csv(DATA / "phone_review.csv", keep_default_na=False)
    valid = review[review.duplicate_of == ""].copy()
    selected = tune_groups(valid)
    sequence = Counter()
    records = []
    hashes = []
    pixel_ids = set()
    source = ROOT.parent / "自建数据"
    for row in review.itertuples():
        path = source / row.source_path
        sample_id = ""
        if not row.duplicate_of:
            sequence[row.scene] += 1
            sample_id = f"{row.scene}_{sequence[row.scene]:03d}"
            relative = f"raw/{row.scene}/{sample_id}.jpg"
            dest = DATA / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != path.read_bytes():
                raise ValueError(f"已有不同原图，请先核对 {dest}")
            if not dest.exists():
                shutil.copyfile(path, dest)
            path = dest
            records.append(dict(dataset="phone", sample_id=sample_id, filename=relative,
                                scene=row.scene, group_id=row.group_id, rotation_ccw=row.rotation_ccw,
                                split="tune" if row.group_id in selected else "test"))
        image, _ = read_image(path, row.rotation_ccw)
        if sample_id:
            digest = hashlib.sha256(image.tobytes()).digest()
            if digest in pixel_ids:
                raise ValueError(f"预处理后图像重复 {sample_id}")
            pixel_ids.add(digest)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        coeff = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA))[:8, :8]
        hashes.append(np.packbits(coeff > np.median(coeff)))
    phone = pd.DataFrame(records, columns=FIELDS)
    if len(phone) < 200 or set(sequence) != set(SCENES):
        raise ValueError("检查手机数据总量和五类覆盖情况")
    review["phash"] = [h.tobytes().hex() for h in hashes]
    review["sample_id"] = ""
    review.loc[valid.index, "sample_id"] = phone.sample_id.to_numpy()
    review["split"] = review.sample_id.map(phone.set_index("sample_id").split)
    review.to_csv(DATA / "phone_mapping.csv", index=False, encoding="utf-8-sig")
    phone.to_csv(DATA / "phone.csv", index=False, encoding="utf-8-sig")
    print(pd.crosstab(phone.scene, phone.split))
    print("拍摄组", phone.group_id.nunique())
    for i, h in enumerate(hashes):
        for j, other in enumerate(hashes[:i]):
            distance = int(np.unpackbits(h ^ other).sum())
            if distance <= 14:
                print(review.source_id[j], review.source_id[i], distance)


if __name__ == "__main__":
    main()
