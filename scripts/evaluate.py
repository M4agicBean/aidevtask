import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz

from schema import Result, Section, salvage_answer

FIELDS = ("unit", "reference", "flag", "path")


def clean(s: str | None) -> str | None:
    """ Tekst do porównań: jeden rodzaj myślnika, pojedyncze spacje """
    if s is None:
        return None

    s = re.sub("[‐‑‒–—―−]", "-", unicodedata.normalize("NFC", str(s)))

    return " ".join(s.split())


def same(a: str | None, b: str | None, similar: float | None) -> bool:
    """ Równe teksty; przy `similar` wystarczy podobieństwo co najmniej `similar` % """
    if not a or not b:
        return not a and not b

    return a == b or (similar is not None and fuzz.ratio(a, b) >= similar)


def flat_tests(answer: dict) -> list[dict]:
    """ Wszystkie badania jako płaska lista; ścieżka sekcji => pole tekstowe """
    return [{"path": " > ".join(clean(p) for p in s["path"]),
             **{k: clean(t.get(k)) for k in ("name", "value", "unit", "reference", "flag")}}
            for s in answer["sections"] for t in s["tests"]]


def compare(result: dict, gold: dict, similar: float | None) -> tuple[Counter, list[str]]:
    """ Jedno zdjęcie: wynik vs gold. Zwraca (liczniki, opisy błędów) """
    res, gld = flat_tests(result), flat_tests(gold)
    counts = Counter(gold=len(gld), output=len(res))
    pairs: dict[int, int] = {}   # numer badania w wyniku -> numer badania w gold
    wrong, new, alike = [], [], []

    for j, t in enumerate(res):   # 1. ta sama nazwa
        k = next((i for i, g in enumerate(gld) if i not in pairs.values() and g["name"] == t["name"]), None)

        if k is not None:
            pairs[j] = k

    if similar is not None:   # 2. pozostałe: najbardziej podobna nazwa
        for j, t in enumerate(res):
            options = [(fuzz.ratio(t["name"], g["name"]), i) for i, g in enumerate(gld) if i not in pairs.values()]

            if j not in pairs and options and max(options)[0] >= similar:
                score, k = max(options)
                pairs[j] = k
                alike.append(f"podobna nazwa: {t['name']}  ~  {gld[k]['name']}  ({score:.1f}%)")

    for j, t in enumerate(res):
        if j not in pairs:
            counts["fp_not_in_gold"] += 1
            new.append(f"spoza gold: {t['name']} = {t['value']}")
            continue

        g = gld[pairs[j]]
        if not same(t["value"], g["value"], similar):
            counts["fp_wrong_value"] += 1
            wrong.append(f"zła wartość: {t['name']} = {t['value']!r} (gold {g['value']!r})")
            continue

        counts["tp"] += 1
        counts["names_exact"] += t["name"] == g["name"]
        for f in FIELDS:
            equal = same(t[f], g[f], similar)
            counts[f"{f}_equal"] += equal
            counts[f"{f}_missed"] += bool(g[f]) and not t[f]
            counts[f"{f}_wrong"] += bool(t[f]) and not equal

    return counts, wrong + new + alike


def model_only(raw: str) -> dict:
    """ Sama odpowiedź modelu (<nazwa>.raw.txt) w formacie wyniku; odrzucamy tylko pozycje bez nazwy albo wartości """
    answer = salvage_answer(raw)
    sections = [Section(path=s.path, tests=[t for t in s.tests if t.name and t.value]) for s in answer.sections]

    return Result(sections=[s for s in sections if s.tests]).model_dump()


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}%" if b else "  -  "


def report(images: dict[str, tuple[Counter, list[str]]], title: str) -> dict:
    """ Drukuje tabelę dla jednego zestawu ("exact" albo "similar") i zwraca to samo jako słownik do zapisu """
    print(f"\n=== {title} ===")
    print(f"{'zdjęcie':42s} {'gold':>5s} {'wynik':>6s} {'TP':>4s} {'FP zła wartość':>14s} {'FP spoza gold':>13s} "
          f"{'FN':>4s} {'precyzja':>9s} {'czułość':>7s}")

    total: Counter = Counter()
    for name, (c, details) in images.items():
        total += c
        print(f"{name:42s} {c['gold']:5d} {c['output']:6d} {c['tp']:4d} {c['fp_wrong_value']:14d} "
              f"{c['fp_not_in_gold']:13d} {c['gold'] - c['tp']:4d} {pct(c['tp'], c['output']):>9s} "
              f"{pct(c['tp'], c['gold']):>7s}")

        for line in details:
            print(f"     {line}")

    tp, fp_wrong, fp_new = total["tp"], total["fp_wrong_value"], total["fp_not_in_gold"]
    precision = tp / total["output"] if total["output"] else None
    recall = tp / total["gold"] if total["gold"] else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None

    print(f"RAZEM: {total['gold']} badań w gold, {total['output']} w wyniku -> TP {tp}, "
          f"FP {fp_wrong + fp_new} ({fp_wrong} zła wartość, {fp_new} spoza gold), FN {total['gold'] - tp}")
    print(f"precyzja {pct(tp, total['output'])} | czułość {pct(tp, total['gold'])} | "
          f"F1 {'  -  ' if f1 is None else f'{100 * f1:5.1f}%'} | poprawne wartości {pct(tp, tp + fp_wrong)} | "
          f"nazwy przepisane dokładnie {total['names_exact']}/{tp}")
    print(f"{'pole (badania TP)':20s} {'zgodne':>8s} {'pominięte':>9s} {'błędne':>6s}")

    for f in FIELDS:
        print(f"{f:20s} {pct(total[f'{f}_equal'], tp):>8s} {total[f'{f}_missed']:9d} {total[f'{f}_wrong']:6d}")

    return {"images": {name: {**c, "details": details} for name, (c, details) in images.items()},
            "total": dict(total), "precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Porównuje wyniki z odpowiedziami wzorcowymi gold (szczegóły na początku tego pliku).")
    ap.add_argument("results", type=Path, help="folder z wynikami (z extract.py) albo jeden plik .json z wynikiem")
    ap.add_argument("--gold", type=Path, default=Path("results_gold"), help="folder gold albo jeden plik .json gold")
    ap.add_argument("--similar", type=float, default=95,
                    help="zestaw similar: teksty podobne w co najmniej tylu %% liczą się jako równe")
    ap.add_argument("--raw", action="store_true",
                    help="oceń samą odpowiedź modelu (<nazwa>.raw.txt), bez sprawdzenia przez OCR")
    args = ap.parse_args()
    ext, tag = (".raw.txt", "_raw") if args.raw else (".json", "")

    if args.results.is_dir():   # folder: każdy plik gold, który ma wynik o tej samej nazwie
        files = [(g.stem, args.results / (g.stem + ext), g) for g in sorted(args.gold.glob("*.json"))
                 if (args.results / (g.stem + ext)).exists()]
        out = args.results / f"evaluation{tag}.json"
    else:
        stem = args.results.name.removesuffix(ext)
        gold_file = args.gold if args.gold.is_file() else args.gold / (stem + ".json")
        files = [(stem, args.results, gold_file)] if gold_file.exists() else []
        out = args.results.with_name(f"{stem}.evaluation{tag}.json")

    if not files:
        print(f"Nie ma czego porównać: brak odpowiedzi gold w {args.gold} dla {args.results}.")
        return 1

    read = (lambda r: model_only(r.read_text(encoding="utf-8"))) if args.raw else \
        (lambda r: json.loads(r.read_text(encoding="utf-8")))
    loaded = [(name, read(r), json.loads(g.read_text(encoding="utf-8"))) for name, r, g in files]

    if args.raw:
        print("\n*** sama odpowiedź modelu (pliki .raw.txt), bez sprawdzenia przez OCR ***")
    summary = {}

    for key, similar, title in (
            ("exact", None, "exact: tekst jak w gold (pomijamy tylko spacje i rodzaj myślnika)"),
            ("similar", args.similar, f"similar: teksty podobne w co najmniej {args.similar:g}% liczą się jako równe")):
        summary[key] = report({name: compare(res, gld, similar) for name, res, gld in loaded}, title)

    print("\nTP = nazwa i wartość jak w gold | FP = błędny wynik (zła wartość albo nazwa spoza gold)"
          "\nFN = badanie z gold, którego nie oddaliśmy poprawnie | szczegóły na początku evaluate.py"
          "\nprecyzja = TP/(TP+FP): jaka część oddanych wyników jest dobra"
          "\nczułość = TP/(TP+FN): jaką część strony odczytaliśmy")

    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nzapisano {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
