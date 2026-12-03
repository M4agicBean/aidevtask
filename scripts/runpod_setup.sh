#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_BREAK_SYSTEM_PACKAGES=1

echo "== karta, sterownik, Python"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
python3 --version
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Potrzebny Python 3.12 lub nowszy (numpy 2.5)")'

echo "== pakiety (te same wersje co na laptopie)"
python3 -m pip install -r requirements.txt
python3 -m pip uninstall -y torchaudio || true

echo "== szybkie jądra dla NuExtract3 (opcjonalne)"
python3 -m pip install flash-linear-attention==0.6.0 || echo "brak flash-linear-attention: działa, tylko wolniej"
# causal-conv1d (10-20 min)
#     python3 -m pip install causal-conv1d --no-build-isolation

echo "== model do models/NuExtract3"
python3 scripts/download_model.py

# Pierwsze generowanie na nowej maszynie kompiluje jądra GPU (Triton, flash-linear-attention): ok. 30 s, potem są
# w pamięci podręcznej na dysku. Bez rozgrzewki ten jednorazowy koszt zjadłby limit czasu pierwszego zdjęcia.
echo "== rozgrzewka: kompilacja jąder GPU (tylko raz na maszynę)"
python3 -c "import sys; sys.path.insert(0, 'scripts'); from PIL import Image; from nuextract import NuExtract; NuExtract().read(Image.new('RGB', (448, 448), 'white'), max_time=120)" || echo "rozgrzewka się nie udała: pierwsze zdjęcie będzie wolniejsze"

python3 -c "import torch; print('gotowe: PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU', torch.cuda.get_device_name(0))"
