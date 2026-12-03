import json
import re
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator


def _text(v: Any) -> str | None:
    """ Tekst lub liczba -> tekst bez spacji na brzegach. Pusty tekst i każdy inny typ -> None """
    if isinstance(v, bool) or not isinstance(v, (str, int, float)):
        return None
    return str(v).strip() or None


def _field(v: Any) -> str | None:
    """ Jak _text, ale sam myślnik to też puste pole (jednostka, zakres, flaga) """
    v = _text(v)
    return None if v in ("-", "–", "—") else v


def _path(v: Any) -> list[str]:
    """ Lista nagłówków; pojedynczy tekst -> lista z jednym nagłówkiem """
    items = [v] if isinstance(v, str) else v if isinstance(v, list) else []
    return [t for t in map(_text, items) if t]


def _objects(v: Any) -> list:
    """ Lista bez elementów, które nie są obiektami. Cokolwiek innego niż lista -> pusta lista """
    return [x for x in v if isinstance(x, (dict, BaseModel))] if isinstance(v, list) else []


Text = Annotated[str | None, BeforeValidator(_text)]
FieldText = Annotated[str | None, BeforeValidator(_field)]


class Test(BaseModel):
    name: Text = None
    value: Text = None
    unit: FieldText = None
    reference: FieldText = None
    flag: FieldText = None


class Section(BaseModel):
    path: Annotated[list[str], BeforeValidator(_path)] = []
    tests: Annotated[list[Test], BeforeValidator(_objects)] = []


class Result(BaseModel):
    sections: Annotated[list[Section], BeforeValidator(_objects)] = []

    def count_tests(self) -> int:
        return sum(len(s.tests) for s in self.sections)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False, indent=2)


def parse_answer(raw: str) -> Result | None:
    """ Tekst zwrócony przez model -> Result. None, jeśli nie ma w nim poprawnego JSON-a """
    try:
        return Result.model_validate(json.loads(raw[raw.find("{"):raw.rfind("}") + 1]))
    except ValueError:
        return None


# początek listy nagłówków ("path": [...]) albo początek badania ({"name": ...})
_PIECE = re.compile(r'(?P<path>"path"\s*:\s*)|\{\s*"(?:name|value|unit|reference|flag)"\s*:')
_DECODER = json.JSONDecoder()


def salvage_answer(raw: str) -> Result:
    """
    Tekst zwrócony przez model -> Result, odporne na błędy w nawiasach. Czytamy po kolei każdą pełną listę "path"
    (zaczyna nową sekcję) i każde pełne badanie {"name": ...}, niezależnie od tego, w co są zagnieżdżone.
    Dla poprawnego JSON-a wynik jest taki sam jak z parse_answer. Gdy model zgubi "]}" przed nową sekcją, wstawi
    sekcję do listy badań albo odpowiedź zostanie ucięta limitem czasu, przepada tylko uszkodzony kawałek, a nie
    cała strona. Badania i tak sprawdza potem OCR (combine.py).
    """
    sections: list[dict] = [{"path": [], "tests": []}]
    pos = 0
    while m := _PIECE.search(raw, pos):
        try:
            piece, pos = _DECODER.raw_decode(raw, m.end() if m.group("path") else m.start())
        except ValueError:
            pos = m.end()
            continue
        if m.group("path"):
            sections.append({"path": piece, "tests": []})
        else:
            sections[-1]["tests"].append(piece)

    return Result.model_validate({"sections": [s for s in sections if s["path"] or s["tests"]]})




class ImageRun(BaseModel):
    image: str
    status: str = "ok"   # "ok", "błąd: ..." albo opis problemu, np. "limit czasu: ..." (extract.py)
    tilt_corrected_deg: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    tests_model: int = 0 # badania w odpowiedzi NuExtract
    tests_final: int = 0  # badania, które zostały po sprawdzeniu z OCR
    straighten_s: float = 0.0
    nuextract_s: float = 0.0
    ocr_s: float = 0.0
    combine_s: float = 0.0
    total_s: float = 0.0


class ResourceUsage(BaseModel):
    """ Szczyty dla całego przebiegu """
    peak_ram_gb: float
    peak_vram_torch_gb: float | None = None   # sam PyTorch: wagi + pamięć robocza
    peak_vram_gpu_gb: float | None = None     # cała karta: PyTorch + kontekst CUDA
    peak_ram_plus_vram_gb: float
    gpu_name: str | None = None


class RunReport(BaseModel):
    precision: str | None = None
    load_model_s: float = 0.0
    command_s: float = 0.0   # całe polecenie: start Pythona, biblioteki, ładowanie modelu i wszystkie zdjęcia
    images: list[ImageRun] = []
    resources: ResourceUsage | None = None
