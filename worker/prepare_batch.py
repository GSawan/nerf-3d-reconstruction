"""Prepare a small batch using the existing image-processing environment."""
import hashlib
import json
import sys
from pathlib import Path
from PIL import Image, ImageFilter, ImageStat


def prepare(path, limit):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    with Image.open(path) as im:
        if im.format not in {"PNG", "JPEG", "MPO"} or im.width * im.height > 80000000:
            raise ValueError("Unsupported format or more than 80 megapixels")
        original = im.size
        fmt = im.format
        if max(original) > limit:
            exif = im.getexif()
            if fmt in ("JPEG", "MPO"):
                im.draft("RGB", (round(im.width*limit/max(original)),round(im.height*limit/max(original))))
            im.thumbnail((limit, limit), Image.Resampling.LANCZOS, reducing_gap=2)
            for key, value in zip((256,257), im.size):
                if key in exif:
                    exif[key] = value
            if 34665 in exif:
                detail = exif.get_ifd(34665)
                for key, value in zip((40962,40963), im.size):
                    if key in detail:
                        detail[key] = value
                exif[34665] = detail
            if fmt in ("JPEG","MPO"):
                im.convert("RGB").save(path.with_suffix(".new"), "JPEG", quality=95, subsampling=0, exif=exif)
            else:
                im.save(path.with_suffix(".new"), "PNG", exif=exif)
        small = im.convert("L")
        small.thumbnail((384,384))
        if min(small.size) < 8:
            raise ValueError("Image is too small")
        edges = small.filter(ImageFilter.FIND_EDGES).crop((2,2,small.width-2,small.height-2))
        stats = ImageStat.Stat(small)
        flags = []
        if ImageStat.Stat(edges).var[0] < 12:
            flags.append("blur or low texture")
        if stats.mean[0] < 12 or stats.mean[0] > 245:
            flags.append("extreme exposure")
        result = dict(sha=sha.hexdigest(), size=im.size, original=original, flags=flags, file=path.name)
    if path.with_suffix(".new").exists():
        path.with_suffix(".new").replace(path)
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = []
    for photo in sorted(folder.iterdir()):
        try:
            results.append(prepare(photo, int(sys.argv[2])))
        except Exception as exc:
            sys.exit(f"Photo {int(photo.stem)+1} could not be decoded or resized ({type(exc).__name__}).")
    print(json.dumps(results))

