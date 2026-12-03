import re
import unicodedata
from collections import Counter

from rapidfuzz import fuzz

from ocr import Row
from schema import Result, Section, Test

NAME_MIN_SIM = 0.85   # jak podobna musi być nazwa badania w OCR do nazwy z modelu (OCR myli pojedyncze litery)
DASHES = "‐‑‒–—―−"


def norm(s: str | None) -> str:
    """ Tekst do porównań OCR z modelem: bez spacji, jeden rodzaj myślnika, jedna litera mikro """
    s = unicodedata.normalize("NFC", s or "").replace("µ", "μ")
    s = re.sub(r"\s+", "", s)
    return re.sub(f"[{DASHES}]", "-", s)


def fold(s: str) -> str:
    """ Tylko dla nazw i nagłówków: małe litery bez polskich znaków """
    s = unicodedata.normalize("NFKD", s.lower().replace("ł", "l"))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def is_number(text: str) -> bool:
    return bool(re.match(r"^[<>≤≥=]*\d", norm(text)))


def find_span(words: list[str], target: str | None, start: int = 0) -> tuple[int, int] | None:
    """
    Szuka `target` jako kolejnych słów wiersza, zaczynając od słowa `start`.
    Zwraca (indeks pierwszego słowa, indeks ostatniego słowa) albo None.
    """
    t = norm(target)
    if not t:
        return None

    for i in range(start, len(words)):
        acc = ""
        for j in range(i, min(len(words), i + 10)):
            acc += norm(words[j])
            if acc == t:
                return i, j
            if not t.startswith(acc):
                break
    return None


def find_name(rows: list[Row], name: str) -> list[tuple[float, int, int]]:
    """
    Szuka nazwy badania w każdym wierszu, z tolerancją na błędy OCR (NAME_MIN_SIM).
    Zwraca (podobieństwo, numer wiersza, indeks ostatniego słowa nazwy), od najlepiej pasującego wiersza.
    """
    t = fold(norm(name))
    hits = []

    for r, row in enumerate(rows):
        best = None
        for i in range(len(row.words)):
            acc = ""
            for j in range(i, min(len(row.words), i + 12)):
                acc += fold(norm(row.words[j]))
                if len(acc) > len(t) + 8:
                    break
                s = fuzz.ratio(t, acc) / 100
                if s >= NAME_MIN_SIM and (best is None or s > best[0]):
                    best = (s, r, j)
        if best:
            hits.append(best)

    return sorted(hits, reverse=True)


def min_max_in_row(words: list[str], reference: str, start: int) -> bool:
    """ Zakres "MIN - MAX", który na wydruku stoi w dwóch osobnych kolumnach (bez myślnika między nimi) """
    m = re.fullmatch(r"(.+?)\s*[-–—]\s*(.+)", reference)
    low = m and find_span(words, m.group(1), start)
    return bool(low) and find_span(words, m.group(2), low[1] + 1) is not None


def check_test(t: Test, rows: list[Row], used: set, same_name_count: int) -> tuple[Test | None, list[str]]:
    """
    Sprawdza jedno badanie z modelu. Zwraca (potwierdzone badanie albo None, notatki co i dlaczego odpadło).
    `used` pamięta wartości z OCR, które już potwierdziły jakieś badanie: jedna wydrukowana wartość = jedno badanie.
    """
    if not t.name or not t.value:
        return None, [f"Usunięte {t.name!r}: Pusta nazwa lub wartość"]

    hits = find_name(rows, t.name)
    if not hits:
        return None, [f"Usunięte {t.name} = {t.value}: Nazwa nie jest w OCR"]

    hits = [h for h in hits if h[0] >= hits[0][0] - 0.02]   # tylko wiersze, w których nazwa pasuje najlepiej

    for _, r, name_end in hits:
        words = rows[r].words
        span = find_span(words, t.value, start=name_end + 1)

        if span is None or (r, span) in used:
            continue

        # Wartość musi być pierwszą liczbą po nazwie (inaczej model mógł wziąć liczbę z zakresu referencyjnego).
        # Reguły nie stosujemy, gdy ta sama nazwa jest w odpowiedzi kilka razy: wtedy wartości rozdziela `used`.
        if is_number(t.value) and same_name_count == 1:
            first = next((k for k in range(name_end + 1, len(words)) if is_number(words[k])), None)
            if first != span[0]:
                continue

        used.add((r, span))
        kept, notes = Test(name=t.name, value=t.value), []

        for field in ("unit", "reference", "flag"):
            v = getattr(t, field)
            if v is None:
                continue
            if find_span(words, v) or (field == "reference" and min_max_in_row(words, v, span[1] + 1)):
                setattr(kept, field, v)
            else:
                notes.append(f"{t.name}: {field} {v!r} -> null (brak w wierszu)")

        return kept, notes

    return None, [f"Usunięte {t.name} = {t.value}: OCR nie odczytał wartości obok nazwy"]


def find_heading_row(rows: list[Row], text: str) -> int | None:
    """
    Numer wiersza, w którym stoi nagłówek (litera w literę, bez polskich znaków), albo None.
    Wiersz typu "etykieta: wartość" (np. "Płeć: MĘŻCZYZNA") to dane pacjenta, nie nagłówek.
    """
    t = fold(norm(text)).rstrip(":")

    for r, row in enumerate(rows):
        texts = [norm(w) for w in row.words]

        for i in range(len(texts)):
            acc = ""
            for j in range(i, len(texts)):
                acc += fold(texts[j])

                if acc.rstrip(":") == t:
                    rest = "".join(texts[j + 1:])
                    is_label = (texts[j].endswith(":") and rest != "") or (rest.startswith(":") and rest != ":")
                    is_value = i > 0 and texts[i - 1].endswith(":")
                    if not (is_label or is_value):
                        return r
                    break

                if not t.startswith(acc.rstrip(":")) or len(acc) > len(t) + 1:
                    break
    return None


def check_result(answer: Result, rows: list[Row]) -> tuple[Result, list[str]]:
    """ Odpowiedź modelu + wiersze OCR -> (sprawdzony wynik, notatki) """
    notes: list[str] = []
    used: set = set()
    sections: list[Section] = []
    name_counts = Counter(fold(norm(t.name)) for s in answer.sections for t in s.tests)

    for s in answer.sections:
        path = []
        for heading in s.path:
            if find_heading_row(rows, heading) is not None:
                path.append(heading)
            else:
                notes.append(f"Nagłówek {heading!r} usunięty ze ścieżki!")

        tests = []
        for t in s.tests:
            kept, test_notes = check_test(t, rows, used, name_counts[fold(norm(t.name))])
            notes += test_notes
            if kept:
                tests.append(kept)

        sections.append(Section(path=path, tests=tests))

    # Nagłówek bez badań, który stoi tuż nad nagłówkiem następnej sekcji, jest jego rodzicem
    for a, b in zip(sections, sections[1:]):
        if a.tests or not a.path or len(b.path) != 1:
            continue

        ra, rb = find_heading_row(rows, a.path[-1]), find_heading_row(rows, b.path[0])
        if ra is not None and rb == ra + 1 and rows[rb].y - rows[ra].y <= 1.8 * rows[ra].h:
            b.path = a.path + b.path

    return Result(sections=[s for s in sections if s.tests]), notes
