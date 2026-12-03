import argparse
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import psutil

from combine import check_result
from monitor import CPU_THREADS, gpu_used_bytes, resource_usage, timed
from nuextract import NuExtract
from ocr import ocr_rows
from preprocess import load_image, straighten
from schema import ImageRun, Result, RunReport, parse_answer, salvage_answer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TIME_BUDGET_S = 55   # limit z zadania 60 s
RESERVE_S = 2        # tyle sekund przed końcem limitu model musi skończyć pisać


def log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def collect_images(inputs: list[str]) -> list[Path]:
    """ Pliki zostają, jak są, folder zamienia się w listę zdjęć, które w nim leżą """
    paths: list[Path] = []
    for p in map(Path, inputs):
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS) if p.is_dir() else [p]
    return paths


def process_photo(path: Path, model: NuExtract, deadline: float) -> tuple[Result, ImageRun, str, list[str]]:
    """
    Jedno zdjęcie przez wszystkie etapy. Zwraca (wynik, pomiary, surowa odpowiedź modelu, notatki ze sprawdzania).
    deadline: chwila (time.time()), przed którą trzeba skończyć.
    Nigdy nie rzuca wyjątku: przy błędzie wynik jest pusty, a run.status mówi dlaczego.
    """
    final, run, raw, notes = Result(), ImageRun(image=path.name), "", []

    with timed(run, "total_s"):
        try:
            with timed(run, "straighten_s"):
                img, run.tilt_corrected_deg = straighten(load_image(path))

            with timed(run, "ocr_s"):
                rows = ocr_rows(img)

            if not rows:
                run.status = "OCR nie znalazł tekstu"
                return final, run, raw, notes

            max_time = max(1.0, deadline - time.time() - RESERVE_S)
            with timed(run, "nuextract_s"):
                raw, run.tokens_in, run.tokens_out = model.read(img, max_time=max_time)

            if run.nuextract_s >= max_time:
                run.status = "limit czasu: odpowiedź ucięta, pełne badania zachowane"
            elif parse_answer(raw) is None:
                run.status = "odpowiedź modelu nie jest poprawnym JSON-em, pełne badania zachowane"

            answer = salvage_answer(raw)   # dla poprawnego JSON-a to samo co parse_answer
            run.tests_model = answer.count_tests()

            with timed(run, "combine_s"):
                final, notes = check_result(answer, rows)

        except Exception as e:
            run.status = f"błąd: {type(e).__name__}: {e}"

    run.tests_final = final.count_tests()
    return final, run, raw, notes


def main() -> int:
    ap = argparse.ArgumentParser(description="Zdjęcie wyniku badań laboratoryjnych -> JSON z wynikami badań.")
    ap.add_argument("inputs", nargs="+", help="zdjęcia albo foldery ze zdjęciami")
    ap.add_argument("-o", "--output", help="jedno zdjęcie: zapisz JSON do tego pliku (UTF-8) zamiast na stdout")
    ap.add_argument("--out-dir",
                    help="folder na wszystkie wyniki (domyślnie przy kilku zdjęciach: results-<data>-<godzina>)")
    ap.add_argument("--precision", choices=["auto", "4bit", "bf16"], default="auto",
                    help="auto: bf16 na karcie z co najmniej 14 GB, inaczej 4-bit")
    ap.add_argument("--time-budget", type=float, default=TIME_BUDGET_S,
                    help="limit czasu na zdjęcie w sekundach, przy jednym zdjęciu liczony od startu programu, "
                         "razem z ładowaniem modelu")
    args = ap.parse_args()
    program_start = psutil.Process().create_time()   # razem z importem bibliotek

    paths = collect_images(args.inputs)
    out_dir = None
    if len(paths) > 1 or args.out_dir:
        out_dir = Path(args.out_dir or f"results-{datetime.now():%Y%m%d-%H%M%S}")
        out_dir.mkdir(parents=True, exist_ok=True)

    report, final, failed = RunReport(), Result(), False
    gpu_used_at_start = gpu_used_bytes()

    with redirect_stdout(sys.stderr):
        if not paths:
            log("nie znaleziono zdjęć w: " + ", ".join(args.inputs))
        else:
            try:
                with timed(report, "load_model_s"):
                    model = NuExtract(args.precision)
                report.precision = model.precision
                log(f"NuExtract3 załadowany ({model.precision}) w {report.load_model_s:.0f} s | "
                    f"wątki CPU: {CPU_THREADS}")
            except Exception as e:
                log(f"błąd: nie udało się załadować modelu: {type(e).__name__}: {e}")
                paths, failed = [], True

        names: set[str] = set()
        for path in paths:
            name = path.stem if path.stem not in names else path.name   # 1.jpeg i 1.webp -> 1.json i 1.webp.json
            names.add(name)

            start = program_start if len(paths) == 1 else time.time()
            final, run, raw, notes = process_photo(path, model, deadline=start + args.time_budget)
            report.images.append(run)
            failed |= run.status.startswith("błąd")

            log(f"{path.name:44s} zdjęcie {run.total_s:5.1f} s (bez ładowania modelu)  "
                f"pochylenie {run.tilt_corrected_deg:+5.1f}°  prostowanie {run.straighten_s:4.1f} s  "
                f"NuExtract {run.nuextract_s:6.1f} s  OCR {run.ocr_s:4.1f} s  sprawdzanie {run.combine_s:4.2f} s  "
                f"badania {run.tests_model:3d} -> {run.tests_final:3d}  {run.status}")

            if out_dir:
                (out_dir / f"{name}.json").write_text(final.to_json(), encoding="utf-8")
                (out_dir / f"{name}.raw.txt").write_text(raw, encoding="utf-8")  # co napisał model
                (out_dir / f"{name}.check.txt").write_text("\n".join(notes), encoding="utf-8")  # co odrzucił OCR

    report.resources = r = resource_usage(gpu_used_at_start)
    log(f"szczyt RAM {r.peak_ram_gb} GB | szczyt VRAM {r.peak_vram_torch_gb} GB (PyTorch), {r.peak_vram_gpu_gb} GB "
        f"(cała karta) | RAM + VRAM {r.peak_ram_plus_vram_gb} GB | GPU {r.gpu_name}")
    report.command_s = round(time.time() - program_start, 1)
    log(f"całe polecenie {report.command_s} s (start Pythona, biblioteki, ładowanie modelu {report.load_model_s} s "
        f"i zdjęcia)")

    if out_dir:
        (out_dir / "run_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        log(f"wyniki w {out_dir}")
    elif args.output:
        Path(args.output).write_text(final.to_json() + "\n", encoding="utf-8")
    else:
        sys.stdout.buffer.write((final.to_json() + "\n").encode("utf-8"))

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
