import json
from pathlib import Path
from typing import Any

import torch
import transformers.modeling_utils
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from monitor import CPU_THREADS

_safe_open = transformers.modeling_utils.safe_open


def _safe_open_pread(*args: Any, **kwargs: Any) -> Any:
    kwargs["backend"] = "pread"
    return _safe_open(*args, **kwargs)


transformers.modeling_utils.safe_open = _safe_open_pread

MODEL_ID = "numind/NuExtract3"
REVISION = "c99dc8f5641b866aa0192b6ea78f84bf9f3535f1"   # (2026-08-20)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "NuExtract3"

TEMPLATE = {
    "sections": [
        {
            "path": ["verbatim-string"],
            "tests": [
                {
                    "name": "verbatim-string",
                    "value": "verbatim-string",
                    "unit": "verbatim-string",
                    "reference": "verbatim-string",
                    "flag": "verbatim-string",
                }
            ],
        }
    ]
}

INSTRUCTIONS = """\
Extract every laboratory test result visible in the image.
- Copy name, value, unit and reference exactly as printed: keep decimal commas, operators such as "<" or ">=", Polish letters, letter case and asterisks. Do not convert units or normalize values.
- unit contains only the unit. reference is the whole reference range as one string; if the minimum and maximum are printed in separate columns, write "MIN - MAX".
- flag is the marker printed next to the result (for example ↑, ↓, H, L, *), copied as it looks.
- Use null for any field that is empty or not printed.
- A heading names a group of tests and has no result of its own (for example a department such as "Hematologia", then a panel such as "Morfologia krwi"). Put headings in path from the outermost to the innermost, copied exactly. If tests have no heading above them, path is [].
- Every test must have a printed result value. Never output a heading as a test.
- Keep the order of the document: top to bottom, left to right.
- Skip patient data, the laboratory header and footer, method descriptions, comments, signatures, stamps and barcodes.
- Ignore hand-drawn marks such as circles, digits or notes, but still read the printed text under them.
- If a fragment cannot be read, skip it. Never guess and never add tests that are not in the image.
"""

BF16_MIN_VRAM_GB = 14    # "auto": pełna precyzja (bf16, ~10 GB VRAM) od tylu GB na karcie, poniżej 4 bity (~5 GB)
MAX_NEW_TOKENS = 4096    # najdłuższa odpowiedź, jaką model może napisać


class NuExtract:

    def __init__(self, precision: str = "auto") -> None:
        """ precision: "bf16", "4bit" albo "auto" (wybór według pamięci karty) """
        if not (MODEL_DIR / "config.json").exists():
            raise FileNotFoundError(f"Brak modelu NuExtract3 w folderze {MODEL_DIR}")

        if not torch.cuda.is_available():
            raise RuntimeError("Brak CUDA GPU")

        if precision == "auto":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            precision = "bf16" if vram_gb >= BF16_MIN_VRAM_GB else "4bit"

        self.precision = precision
        torch.set_num_threads(CPU_THREADS)

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["model.visual", "lm_head"],  # vision encoder
        ) if precision == "4bit" else None

        self.processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda",
            quantization_config=quant_config,
        ).eval()

    def read(self, img: Image.Image, max_time: float | None = None) -> tuple[str, int, int]:
        """
        Jedno przejście modelu przez zdjęcie. Zwraca (tekst odpowiedzi, tokeny wejścia, tokeny odpowiedzi).
        max_time: po tylu sekundach generowanie jest przerywane, a odpowiedź jest ucięta (patrz salvage_answer)
        """
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": img}]}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            template=json.dumps(TEMPLATE, indent=4, ensure_ascii=False),
            instructions=INSTRUCTIONS,
            enable_thinking=False,
        ).to(self.model.device)

        n_in = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, max_time=max_time)

        new_tokens = out[:, n_in:]
        raw = self.processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        return raw, n_in, new_tokens.shape[1]
