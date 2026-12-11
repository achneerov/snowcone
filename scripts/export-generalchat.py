"""Export the trained decoder to ONNX and split it into verified 16 MiB files.

Run with a Python environment containing numpy and onnx (onnxruntime for INT8):
python scripts/export-generalchat.py /path/to/GeneralChat-iMac
"""
import hashlib
import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--output', type=Path, default=Path('llm/generalchat'))
parser.add_argument('--name', default='GeneralChat 30M')
parser.add_argument('--int8', action='store_true', help='Quantize constant matrix weights for smaller CPU/browser downloads.')
args = parser.parse_args()
source = args.source
destination = args.output
destination.mkdir(parents=True, exist_ok=True)
checkpoint = args.checkpoint or source / 'sft/final-model.safetensors'
raw = checkpoint.read_bytes()
header_size = struct.unpack('<Q', raw[:8])[0]
header = json.loads(raw[8:8 + header_size])
weights = {}
for name, spec in header.items():
    if name == '__metadata__':
        continue
    assert spec['dtype'] == 'F32'
    start, end = spec['data_offsets']
    weights[name] = np.frombuffer(raw, '<f4', (end - start) // 4,
                                8 + header_size + start).reshape(spec['shape'])

nodes, initializers = [], []
counter = 0


def constant(name, value, dtype=None):
    initializers.append(N.from_array(np.asarray(value, dtype=dtype), name))
    return name


def op(kind, *inputs, **attributes):
    global counter
    counter += 1
    output = f'v{counter}'
    nodes.append(H.make_node(kind, list(inputs), [output], **attributes))
    return output


def axes(value):
    return constant(f'axes{len(initializers)}', value, np.int64)


def linear(x, name):
    return op('MatMul', x, constant(name, weights[name].T.copy()))


def norm(x, name):
    variance = op('ReduceMean', op('Mul', x, x), axes=[-1], keepdims=1)
    return op('Mul', op('Div', x, op('Sqrt', op('Add', variance, epsilon))),
              constant(name, weights[name]))


zero = constant('zero', 0, np.int64)
one = constant('one', 1, np.int64)
epsilon = constant('epsilon', 1e-5, np.float32)
past_length = op('Gather', op('Shape', 'past_k'), constant('past_axis', 3, np.int64))
sequence_length = op('Gather', op('Shape', 'input_ids'), one)
total_length = op('Add', past_length, sequence_length)
positions = op('Range', past_length, total_length, one)
key_positions = op('Range', zero, total_length, one)
allowed = op('LessOrEqual', op('Unsqueeze', key_positions, axes([0])),
             op('Unsqueeze', positions, axes([1])))
mask = op('Where', allowed, constant('mask_zero', 0, np.float32),
          constant('mask_negative', -1e9, np.float32))
angles = np.arange(512, dtype=np.float32)[:, None] * (
    10000 ** (-np.arange(32, dtype=np.float32) * 2 / 64))[None, :]
cos = op('Gather', constant('rope_cos', np.cos(angles)), positions)
sin = op('Gather', constant('rope_sin', np.sin(angles)), positions)


def rope(x):
    first = op('Slice', x, axes([0]), axes([32]), axes([-1]))
    second = op('Slice', x, axes([32]), axes([64]), axes([-1]))
    return op('Concat', op('Sub', op('Mul', first, cos), op('Mul', second, sin)),
              op('Add', op('Mul', second, cos), op('Mul', first, sin)), axis=-1)


embedding = constant('emb', weights['emb'])
x = op('Gather', embedding, 'input_ids')
new_keys, new_values = [], []
for layer in range(16):
    prefix = f'blocks.{layer}.'
    qkv = linear(norm(x, prefix + 'a'), prefix + 'qkv.w')
    q = op('Slice', qkv, axes([0]), axes([384]), axes([-1]))
    k = op('Slice', qkv, axes([384]), axes([512]), axes([-1]))
    v = op('Slice', qkv, axes([512]), axes([640]), axes([-1]))
    def heads(value, count):
        return op('Transpose', op('Reshape', value, axes([1, -1, count, 64])), perm=[0, 2, 1, 3])
    q, k, v = rope(heads(q, 6)), rope(heads(k, 2)), heads(v, 2)
    index = constant(f'layer_{layer}', layer, np.int64)
    k = op('Concat', op('Gather', 'past_k', index), k, axis=2)
    v = op('Concat', op('Gather', 'past_v', index), v, axis=2)
    new_keys.append(op('Unsqueeze', k, axes([0])))
    new_values.append(op('Unsqueeze', v, axes([0])))
    repeats = constant(f'heads_{layer}', [0, 0, 0, 1, 1, 1], np.int64)
    repeated_k = op('Gather', k, repeats, axis=1)
    repeated_v = op('Gather', v, repeats, axis=1)
    scores = op('Mul', op('MatMul', q, op('Transpose', repeated_k, perm=[0, 1, 3, 2])),
                constant(f'scale_{layer}', .125, np.float32))
    attention = op('MatMul', op('Softmax', op('Add', scores, mask), axis=-1), repeated_v)
    joined = op('Reshape', op('Transpose', attention, perm=[0, 2, 1, 3]), axes([1, -1, 384]))
    x = op('Add', x, linear(joined, prefix + 'o.w'))
    gu = linear(norm(x, prefix + 'b'), prefix + 'gu.w')
    g = op('Slice', gu, axes([0]), axes([1024]), axes([-1]))
    u = op('Slice', gu, axes([1024]), axes([2048]), axes([-1]))
    x = op('Add', x, linear(op('Mul', op('Mul', g, op('Sigmoid', g)), u), prefix + 'down.w'))

last = op('Gather', norm(x, 'fin'), constant('last', -1, np.int64), axis=1)
head = constant('lm_head', weights['emb'].T.copy()) if args.int8 else op('Transpose', embedding, perm=[1, 0])
logits = op('MatMul', last, head)
nodes.append(H.make_node('Identity', [logits], ['logits']))
nodes.append(H.make_node('Concat', new_keys, ['present_k'], axis=0))
nodes.append(H.make_node('Concat', new_values, ['present_v'], axis=0))
inputs = [H.make_tensor_value_info('input_ids', T.INT64, [1, 'sequence'])]
inputs += [H.make_tensor_value_info(name, T.FLOAT, [16, 1, 2, 'past', 64]) for name in ('past_k', 'past_v')]
outputs = [H.make_tensor_value_info('logits', T.FLOAT, [1, 12288])]
outputs += [H.make_tensor_value_info(name, T.FLOAT, [16, 1, 2, 'total', 64]) for name in ('present_k', 'present_v')]
graph = H.make_graph(nodes, 'generalchat', inputs, outputs, initializers)
model = H.make_model(graph, opset_imports=[H.make_opsetid('', 17)], producer_name='snowcone')
model.ir_version = 9
onnx.checker.check_model(model)
data = model.SerializeToString()
if args.int8:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    with tempfile.TemporaryDirectory() as temporary:
        before = Path(temporary) / 'float32.onnx'
        after = Path(temporary) / 'int8.onnx'
        before.write_bytes(data)
        quantize_dynamic(str(before), str(after), per_channel=True,
                         weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul'],
                         extra_options={'MatMulConstBOnly': True})
        data = after.read_bytes()
parts = []
for offset in range(0, len(data), 16 * 1024 * 1024):
    chunk = data[offset:offset + 16 * 1024 * 1024]
    filename = f'model-{len(parts) + 1:03}.bin'
    (destination / filename).write_bytes(chunk)
    parts.append(dict(file=filename, bytes=len(chunk), sha256=hashlib.sha256(chunk).hexdigest()))
tokenizer = (source / 'data/tokenizer.json').read_bytes()
(destination / 'tokenizer.json').write_bytes(tokenizer)
manifest = dict(name=args.name, format='onnx', precision='dynamic-int8' if args.int8 else 'float32', contextLength=512,
                parameters=29897088, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                sourceSha256=hashlib.sha256(raw).hexdigest(),
                tokenizer=dict(file='tokenizer.json', bytes=len(tokenizer), sha256=hashlib.sha256(tokenizer).hexdigest()),
                chunks=parts)
(destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
for old in destination.glob('model-*.bin'):
    if old.name not in {part['file'] for part in parts}:
        old.unlink()
print(json.dumps(dict(bytes=len(data), chunks=len(parts), largest=max(p['bytes'] for p in parts))))
