"""Measure full-frame RGB deviations from the saved Cycles reference renders."""

from pathlib import Path

from PIL import Image, ImageChops, ImageStat

RENDERS = Path(__file__).resolve().parents[1] / "renders"


def errors(view):
    suffix = "" if view == "lake" else "_" + view
    with Image.open(RENDERS / f"lodge{suffix}.png") as source:
        reference = source.convert("RGB")
    for version in ("agent3d", "optics", "final", "caustics", "v4"):
        with Image.open(RENDERS / f"lodge_{version}_{view}.png") as frame:
            assert frame.size == (1920, 1200)
            # Compare at the reference resolution, without fitting exposure or cropping.
            rgb = frame.convert("RGB").resize(reference.size, Image.Resampling.LANCZOS)
        diff = ImageChops.difference(rgb, reference)
        yield sum(ImageStat.Stat(diff).mean) / 3


if __name__ == "__main__":
    print("RGB MAE (0–255)     v1      v2      v3  v3+caustics   v4")
    for view in ("lake", "deck", "dock"):
        print(f"{view:16}" + "".join(f"{e:8.2f}" for e in errors(view)))
