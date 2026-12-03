from pathlib import Path

import numpy as np
from deskew import determine_skew
from PIL import Image, ImageOps

MAX_SIDE = 2000      # większe zdjęcia są zmniejszane do tego rozmiaru (px)
MIN_TILT_DEG = 0.5   # mniejszego przekrzywienia nie poprawiamy


def load_image(path: Path) -> Image.Image:
    """ Otwiera zdjęcie, stosuje obrót zapisany w EXIF, przezroczystość zamienia na białe tło, zmniejsza za duże """
    img = ImageOps.exif_transpose(Image.open(path))

    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)

    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return img


def straighten(img: Image.Image) -> tuple[Image.Image, float]:
    """ Prostuje zdjęcie przekrzywione o co najmniej MIN_TILT_DEG. Zwraca (zdjęcie, poprawiony kąt w stopniach) """
    gray = img.convert("L")
    gray.thumbnail((1000, 1000))
    angle = determine_skew(np.asarray(gray), min_deviation=0.25)

    if angle is None or abs(angle) < MIN_TILT_DEG:
        return img, 0.0

    img = img.rotate(float(angle), expand=True, fillcolor="white", resample=Image.Resampling.BICUBIC)
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return img, round(float(angle), 2)
