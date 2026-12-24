"""Offline lathe approximation for centred frontal views on a uniform background."""

import base64
import itertools
from io import BytesIO
from statistics import median

from agent3d.desk import require


def image_lib():
    from PIL import Image, ImageChops, ImageFilter, ImageOps

    return Image, ImageChops, ImageFilter, ImageOps


def reference(encoded):
    Image, _, _, ImageOps = image_lib()
    raw = base64.b64decode(encoded, validate=True)
    require(len(raw) <= 4_000_000, "Максимум 4 МБ")
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as src:
        require(src.width * src.height <= 16000000, "Изображение слишком большое")
        rgb = ImageOps.exif_transpose(src).convert("RGBA")
        rgb.thumbnail((1024, 1024))
        result = Image.new("RGB", rgb.size, "white")
        result.paste(rgb, mask=rgb.getchannel("A"))
        stream = BytesIO()
        result.save(stream, format="PNG")
        return stream.getvalue()


def profile(png):
    Image, Chops, Filter, _ = image_lib()
    im = Image.open(BytesIO(png)).convert("RGB")
    w, h = im.size
    require(min(w, h) >= 40, "Размер изображения должен быть не меньше 40 пикселей")
    samples = [im.getpixel((x, y)) for x in (2, w - 3) for y in range(0, h, 5)]
    bg = tuple(int(median(ch)) for ch in zip(*samples))
    delta = Chops.difference(im, Image.new("RGB", im.size, bg))
    r, g, b = delta.split()
    mask = (
        Chops.lighter(Chops.lighter(r, g), b)
        .point(lambda v: 255 if v > 12 else 0)
        .filter(Filter.MedianFilter(3))
    )
    rows = []
    for y in range(h):
        line = mask.crop((0, y, w, y + 1))
        span = line.getbbox()
        if span and span[2] - span[0] >= 3:
            a, _, z, _ = span
            rows.append((y, z - a, im.getpixel(((a + z) // 2, y))))
    require(
        len(rows) >= 40 and rows[-1][0] - rows[0][0] < len(rows) * 1.1,
        "Нужен единый силуэт на однотонном фоне",
    )
    return [
        rows[round(i * (len(rows) - 1) / 255)][1] / len(rows) for i in range(256)
    ], [rows[round(i * (len(rows) - 1) / 255)][2] for i in range(256)]


def score(a, b):
    return sum(map(min, a, b)) / sum(map(max, a, b))


def cuts(widths, rendered, edges):
    # Split the band with the largest integrated residual at a real width transition.
    candidates = []
    for start, end in itertools.pairwise(edges):
        if end - start < 8:
            continue
        loss = sum(abs(widths[i] - rendered[i]) for i in range(start, end))
        for i in range(start + 3, end - 2):
            jump = abs(median(widths[i - 3 : i]) - median(widths[i : i + 3]))
            if jump > 0.012:
                candidates.append((loss * jump, i))
    if not candidates:
        return False
    edges.append(max(candidates)[1])
    edges.sort()
    return True


def reconstruct(profile_data, edges, height):
    widths, colors = profile_data
    parts = {}
    previous = None
    for i, (a, b) in enumerate(reversed(list(itertools.pairwise(edges)))):
        name = f"band{i}"
        d = round(median(widths[a:b]) * height, 6)
        color = "#" + "".join(f"{int(median(c)):02x}" for c in zip(*colors[a:b]))
        parts[name] = {
            "shape": "cylinder",
            "size": [d, d, round((b - a) * height / 256, 6)],
            "color": color,
            "on": [previous] if previous else [],
        }
        previous = name
    return {"objects": parts}
