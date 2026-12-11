"""Check float32 ONNX logits and cached decoding against the MLX checkpoint.

In the training environment:
  python verify_export.py reference --checkpoint candidate/best-model.safetensors \
    --tokenizer /path/to/tokenizer.json --out reference.npz
In the export environment:
  python verify_export.py check --model /path/to/float32-export --reference reference.npz
"""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
sub = parser.add_subparsers(dest='command', required=True)
reference = sub.add_parser('reference')
reference.add_argument('--checkpoint', required=True)
reference.add_argument('--tokenizer', required=True)
reference.add_argument('--out', required=True)
check = sub.add_parser('check')
check.add_argument('--model', required=True)
check.add_argument('--reference', required=True)
args = parser.parse_args()

if args.command == 'reference':
    import mlx.core as mx
    from model import LM
    from tokenizers import Tokenizer
    mx.set_cache_limit(128 * 2**20)
    net = LM(compute=mx.float32)
    net.load_weights(args.checkpoint)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    values = {}
    prompts = ['Hi', 'What is 12 + 7?', 'Calculate 81 / 9.',
               'A shop has 4 boxes with 6 pencils each. It sells 5 pencils. How many remain?',
               'Café, ocean, and a snowy day.']
    for index, prompt in enumerate(prompts):
        ids = np.array([[0, 3, *tokenizer.encode(prompt).ids, 1, 4]], np.int64)
        logits, cache = net(mx.array(ids), use_cache=True)
        mx.eval(logits, cache)
        next_id = int(mx.argmax(logits[0, -1]).item())
        after, _ = net(mx.array([[next_id]]), cache=cache, use_cache=True)
        mx.eval(after)
        values[f'ids{index}'] = ids
        values[f'logits{index}'] = np.array(logits[:, -1], np.float32)
        values[f'k{index}'] = np.stack([np.array(pair[0]) for pair in cache])
        values[f'v{index}'] = np.stack([np.array(pair[1]) for pair in cache])
        values[f'next{index}'] = np.array([[next_id]], np.int64)
        values[f'cached{index}'] = np.array(after[:, -1], np.float32)
    np.savez(args.out, **values)
    print(json.dumps({'reference_prompts': len(prompts), 'checkpoint': args.checkpoint}))
else:
    import onnxruntime as ort
    root = Path(args.model)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('precision', 'float32') != 'float32':
        raise ValueError('Strict numerical parity is for float32; evaluate quantized accuracy separately.')
    model = b''.join((root / part['file']).read_bytes() for part in manifest['chunks'])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model, sess_options=options, providers=['CPUExecutionProvider'])
    data = np.load(args.reference)
    maximum = 0.
    for index in range(5):
        empty = np.zeros((16, 1, 2, 0, 64), np.float32)
        logits, k, v = session.run(None, dict(input_ids=data[f'ids{index}'], past_k=empty, past_v=empty))
        cached, _, _ = session.run(None, dict(input_ids=data[f'next{index}'], past_k=k, past_v=v))
        for actual, expected in [(logits, data[f'logits{index}']), (cached, data[f'cached{index}'])]:
            error = float(np.abs(actual - expected).max())
            maximum = max(maximum, error)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
            assert np.array_equal(actual.argmax(-1), expected.argmax(-1))
    print(json.dumps({'passed': True, 'prompts': 5, 'cached_steps': 5,
                      'max_absolute_logit_error': maximum, 'model_sha256': manifest['sha256']}))
