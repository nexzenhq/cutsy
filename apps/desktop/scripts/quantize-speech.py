"""Builds the 4-bit English speech encoder that Cutsy downloads as `speech-en`.

    uv run --with onnx,onnxruntime,onnx-ir scripts/quantize-speech.py <fp32 folder> <encoder.int4.onnx>

The input folder holds encoder.onnx and encoder.weights from
https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2. Pack the result with that
model's decoder.int8.onnx, joiner.int8.onnx and tokens.txt, then pin the archive in tool-manifest.json.
"""

import sys

import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)

source, destination = sys.argv[1:]
model = onnx.load(f"{source}/encoder.onnx")
graph = model.graph
weights = {tensor.name: tensor for tensor in graph.initializer}

# A pointwise 1-D convolution is a matrix product, and only matrix products have 4-bit kernels.
nodes = []
for node in graph.node:
    weight = weights.get(node.input[1]) if node.op_type == "Conv" else None
    if weight is None or len(weight.dims) != 3 or weight.dims[2] != 1:
        nodes.append(node)
        continue
    name = node.name
    matrix = numpy_helper.to_array(weight)[:, :, 0].T.copy()
    graph.initializer.remove(weight)
    graph.initializer.append(numpy_helper.from_array(matrix, f"{name}_w"))
    nodes.append(helper.make_node("Transpose", [node.input[0]], [f"{name}_t"], f"{name}/t0", perm=[0, 2, 1]))
    nodes.append(helper.make_node("MatMul", [f"{name}_t", f"{name}_w"], [f"{name}_m"], f"{name}/MatMul"))
    output = f"{name}_m"
    if len(node.input) > 2:
        nodes.append(helper.make_node("Add", [output, node.input[2]], [f"{name}_a"], f"{name}/bias"))
        output = f"{name}_a"
    nodes.append(helper.make_node("Transpose", [output], [node.output[0]], f"{name}/t1", perm=[0, 2, 1]))
del graph.node[:]
graph.node.extend(nodes)

config = DefaultWeightOnlyQuantConfig(block_size=64, is_symmetric=True, accuracy_level=4, bits=4)
quantizer = MatMulNBitsQuantizer(model, algo_config=config)
quantizer.process()
onnx.save(quantizer.model.model, destination)
