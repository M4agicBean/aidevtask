import re
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from rapidocr import RapidOCR

from monitor import CPU_THREADS

# słowa z niską pewnością są odrzucane
OCR = RapidOCR(params={
    "Global.log_level": "error",
    "EngineConfig.onnxruntime.intra_op_num_threads": CPU_THREADS,
})
ARROWS = "↑↓▲▼△▽⬆⬇←→"


@dataclass
class Row:
    words: list[str] # słowa wiersza od lewej do prawej
    y: float# pionowy środek wiersza (px)
    h: float# typowa wysokość linii tekstu na tym zdjęciu (px)


@dataclass
class _Word:
    text: str
    x: float# lewa krawędź
    y: float# pionowy środek
    h: float# wysokość


def split_glued(text: str) -> list[str]:
    """
    Rozdziela to, co OCR skleił w jedno słowo: ":9,8" -> ":", "9,8" | "↑5,2" -> "↑", "5,2" | "12mg/dl" -> "12", "mg/dl"
    """
    parts, out = [text], []
    m = re.match(r"^([:.·…]+)(.+)$", text) # dwukropek lub kropki przed słowem
    if m:
        parts = [m.group(1), m.group(2)]

    m = re.match(f"^([{ARROWS}]+)(.+)$", parts[-1]) # flaga przed słowem
    if m:
        parts = parts[:-1] + [m.group(1), m.group(2)]

    for p in parts:
        g = re.match(r"^([<>≤≥=]*\d+(?:[.,]\d+)?)([x×*]10\^?\d.*|[a-zA-Zμµ%/].*)$", p) # liczba sklejona z jednostką
        out += [g.group(1), g.group(2)] if g else [p]

    return [p for p in out if p]


def ocr_rows(img: Image.Image) -> list[Row]:
    """
    Czyta zdjęcie i zwraca wiersze od góry do dołu.
    Słowa, których pionowe środki dzieli mniej niż pół wysokości linii, należą do tego samego wiersza.
    """
    res = OCR(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), use_cls=False, return_word_box=True)
    if res.txts is None:   # na zdjęciu nie ma tekstu
        return []

    words = []
    for line in res.word_results:
        for text, _score, box in line:
            if not text or box is None:
                continue
            box = np.asarray(box, float)   # 4 rogi słowa: (x, y)
            top, bottom, left = box[:, 1].min(), box[:, 1].max(), box[:, 0].min()
            for piece in split_glued(unicodedata.normalize("NFC", text)):
                words.append(_Word(piece, left, (top + bottom) / 2, bottom - top))

    words.sort(key=lambda w: w.y)
    line_h = float(np.median([w.h for w in words]))
    groups: list[list[_Word]] = []   # słowa kolejnych wierszy
    ys: list[float] = [] # środek każdego wiersza: średnia ze środków jego słów

    for w in words:
        if groups and abs(w.y - ys[-1]) <= 0.5 * line_h:
            groups[-1].append(w)
            ys[-1] += (w.y - ys[-1]) / len(groups[-1])
        else:
            groups.append([w])
            ys.append(w.y)

    return [Row([w.text for w in sorted(g, key=lambda w: w.x)], y, line_h) for g, y in zip(groups, ys)]
