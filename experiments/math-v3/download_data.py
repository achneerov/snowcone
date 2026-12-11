"""Run the first two experiment recipes, then this file and prepare.py.

Use the same Python environment and SNOWCONE_MODEL_SOURCE. Follow preparation
with audit_data.py and train_math.py. The initializer is math-v2's selected
full-precision checkpoint. Challenge questions are used only for exclusion.
"""
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent
data = root / 'data'
data.mkdir(exist_ok=True)
for name in ['multiarith-test.json', 'svamp-test.json']:
    shutil.copyfile(root.parent / 'math-v2/data' / name, data / name)
url = 'https://raw.githubusercontent.com/arkilpatel/SVAMP/78e727689e1c1bebfc4be39c446898e8e10b0518/data/mawps-asdiv-a_svamp/train.csv'
content = urlopen(url, timeout=60).read()
assert hashlib.sha256(content).hexdigest() == 'c761cdc6390a67a285c6c346a2931f61bc8f47430eceaeb123cc3d0263efa821'
(data / 'train-source.csv').write_bytes(content)
