"""Verify the reproduced stage-three data and exact-question exclusions."""
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
data = root / 'data'
protocol = json.loads((root / 'protocol.json').read_text())
source = Path(os.environ.get('SNOWCONE_MODEL_SOURCE', str(Path.home() / 'GeneralChat-iMac')))
tokenizer = Tokenizer.from_file(str(source / 'data/tokenizer.json'))
for name, expected in protocol['data_sha256'].items():
    assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name

def canonical(s):
    return re.sub('[^a-z0-9]', '', s.split('\n', 1)[0].lower())

def questions(split):
    tokens = np.fromfile(data / f'math-{split}.tok', np.uint16).reshape(-1, 193)
    masks = np.fromfile(data / f'math-{split}.mask', np.uint8).reshape(-1, 193)
    result = set()
    for ids, mask in zip(tokens.tolist(), masks.tolist()):
        pos = 0
        while pos < 193 and ids[pos] != 2:
            assert ids[pos:pos+2] == [0, 3]
            end = ids.index(1, pos+2)
            assert ids[end+1] == 4
            answer_end = ids.index(1, end+2)
            assert mask[pos:end+2] == [0] * (end+2-pos)
            assert mask[end+2:answer_end+1] == [1] * (answer_end-end-1)
            result.add(canonical(tokenizer.decode(ids[pos+2:end])))
            pos = answer_end+1
        assert all(value == 2 for value in ids[pos:])
        assert all(value == 0 for value in mask[pos:])
    return result

train, valid = questions('train'), questions('valid')
multi = {canonical(r['question']) for r in json.loads((data / 'multiarith-test.json').read_text())}
svamp = {canonical(r['question']) for r in json.loads((data / 'svamp-test.json').read_text())}
assert not train & (valid | multi | svamp)
print(json.dumps(dict(train_questions=len(train), validation_questions=len(valid),
                      exact_train_valid_overlap=len(train & valid),
                      exact_train_multiarith_overlap=len(train & multi),
                      exact_train_svamp_overlap=len(train & svamp)), indent=2))
