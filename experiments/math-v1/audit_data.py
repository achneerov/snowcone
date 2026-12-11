"""Audit packed assistant masks, exact-question overlap and frozen data hashes.

Run after prepare_math.py and before train_math.py. Exact-string exclusion does
not establish absence of semantic overlap or audit the original pretraining.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
data = root / 'data'
source = Path(os.environ.get('SNOWCONE_MODEL_SOURCE', str(Path.home() / 'GeneralChat-iMac')))
tokenizer = Tokenizer.from_file(str(source / 'data/tokenizer.json'))
protocol = json.loads((root / 'protocol.json').read_text())
for name, expected in protocol['training']['data_sha256'].items():
    assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name

def canonical(question):
    return question.split('\n', 1)[0].strip().lower()

def questions(split):
    sequences = np.fromfile(data / f'math-{split}.tok', np.uint16).reshape(-1, 193)
    masks = np.fromfile(data / f'math-{split}.mask', np.uint8).reshape(-1, 193)
    found = set()
    for packed, mask in zip(sequences.tolist(), masks.tolist()):
        pos = 0
        while pos < len(packed) and packed[pos] != 2:
            assert packed[pos:pos+2] == [0, 3]
            end = packed.index(1, pos + 2)
            assert packed[end + 1] == 4
            answer_end = packed.index(1, end + 2)
            assert all(value == 0 for value in mask[pos:end+2])
            assert all(value == 1 for value in mask[end+2:answer_end+1])
            found.add(canonical(tokenizer.decode(packed[pos+2:end])))
            pos = answer_end + 1
        assert all(value == 2 for value in packed[pos:])
        assert all(value == 0 for value in mask[pos:])
    return found

train = questions('train')
valid = questions('valid')
benchmark = {canonical(row['question']) for row in json.loads((data / 'multiarith-test.json').read_text())}
assert not train & valid
assert not train & benchmark
result = dict(unique_training_questions=len(train), unique_validation_questions=len(valid),
              exact_train_validation_overlap=len(train & valid),
              exact_train_multiarith_test_overlap=len(train & benchmark))
for key, value in result.items():
    assert value == protocol['audits'][key], key
print(json.dumps(result, indent=2))
