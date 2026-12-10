# Two ways to build an ONNX graph

These small experiments inspect the same format at two levels. Start with a hand-built operator, then compare it with the graph an exporter writes.

| Experiment | What to inspect |
| --- | --- |
| [Build a Pad graph by hand](onnxapi/creat_onnx_example.py) | Follow the float input `X`, integer pad widths and constant fill into an opset 11 `Pad` node. The script prints the graph and checks the model. |
| [Export a PyTorch Reshape](convert2onnx/pytorch2onnx_resize.py) | The example takes `1 × 3 × 4 × 5` to `1 × 3 × 5 × 4` with `view`. It keeps the same element order and saves `model/just_reshape.onnx`. The historical filename contains `resize`. |

From the repository root, these commands work with ONNX 1.16.2, NumPy 1.26.4 and PyTorch 2.3.1.

```sh
python onnxapi/creat_onnx_example.py
mkdir -p model
(cd convert2onnx && python pytorch2onnx_resize.py)
```

For graph editing, read the [utility class](tools/tool.py) alongside its [usage examples](test_tool.py). The [original reading list](https://github.com/BBuf/onnx_learn/blob/b90c1e4ed59120242015dc3cac9a15b13892fb53/README.md) covers ONNX graph inspection, simplification and PyTorch tracing. This is a historical learning archive.

The [Zhihu reading guide](docs/zhihu-reading.md) pairs these examples with tutorials on PyTorch export, ONNX graph surgery and tracing a numerical mismatch to a single operator.
