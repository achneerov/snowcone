"""Download the public source splits and verify the frozen experiment's hashes.

On an Apple Silicon Mac, install requirements.txt in a virtual environment.
Set SNOWCONE_MODEL_SOURCE to the original GeneralChat directory (default
~/GeneralChat-iMac), which supplies tokenizer, initial weights and chat replay.
Run download_data.py, prepare_math.py, then train_math.py in this directory.
The original chat replay and initial checkpoint are prerequisites, not downloads.
Use evaluate.py --model ../../llm/math30m --out results.json after export.
"""
import hashlib
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent / 'data'
root.mkdir(exist_ok=True)
sources = {
    'gsm8k-train.jsonl': (
        'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl',
        '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'),
    'multiarith-test.json': (
        'https://huggingface.co/datasets/ChilleD/MultiArith/resolve/144d44c3fb87c0b9097ac9593c789e716a282e3e/test.json',
        'c3a154a48f87e7c38b41f2ad9d878f4b274c843efdabb4ebc0b9958d61f5887c'),
}
for name, (url, expected) in sources.items():
    data = urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'{name}: upstream data changed; refusing an unmatched experiment')
    (root / name).write_bytes(data)
    print(name, len(data), expected)
