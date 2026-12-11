"""Reproduce stage two after running math-v1's recipe.

Use the math-v1 Python environment and SNOWCONE_MODEL_SOURCE directory. Run this
file, prepare.py, audit_data.py, train_math.py. The initializer is the first
stage's full-precision candidate/best-model.safetensors, not its quantized export.
"""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent / 'data'
root.mkdir(exist_ok=True)
hf = 'https://huggingface.co/datasets/ChilleD/MultiArith/resolve/144d44c3fb87c0b9097ac9593c789e716a282e3e/'
sources = {
    'multiarith-train.json': (hf + 'train.json', '36a88b1587623e6b8acfdd365722afd7bc2889b56d57a5b3db3ed50b4751fdca'),
    'multiarith-test.json': (hf + 'test.json', 'c3a154a48f87e7c38b41f2ad9d878f4b274c843efdabb4ebc0b9958d61f5887c'),
    'SVAMP-source.json': ('https://raw.githubusercontent.com/arkilpatel/SVAMP/78e727689e1c1bebfc4be39c446898e8e10b0518/SVAMP.json', '5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e'),
}
for name, (url, expected) in sources.items():
    data = urlopen(url, timeout=60).read()
    assert hashlib.sha256(data).hexdigest() == expected, name
    (root / name).write_bytes(data)
converted = [dict(question=row['Body'].strip() + ' ' + row['Question'].strip(), final_ans=str(row['Answer']))
             for row in json.loads((root / 'SVAMP-source.json').read_text())]
data = json.dumps(converted, indent=2).encode()
assert hashlib.sha256(data).hexdigest() == 'd9d3becb249a5c72764a7345de016014d73c12e93a9667af9a24ce9295467722'
(root / 'svamp-test.json').write_bytes(data)
