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

## Which Pad inputs must a caller supply?

Run this exercise on CPU with Python 3.12.

```sh
python -m pip install onnx==1.23.2 onnxruntime==1.32.0 numpy==2.5.5
python check_pad.py
```

[The experiment](check_pad.py) runs the original graph, saves an edited copy in a temporary directory, reloads it and executes it again. For the 3 × 2 input containing 0 through 5, `pads = [0, 1, 0, 1]` means zero rows above, one column on the left, zero rows below and one column on the right. The fill value is a scalar float. All three results are checked against NumPy.

| Graph and feeds | Required inputs in graph order | First output row |
| --- | --- | --- |
| Original graph, explicit widths | `X, pads, value` | `[-1, 0, 1, -1]` |
| Reloaded graph, default widths | `X, value` | `[-1, 0, 1, -1]` |
| Reloaded graph, override `[0, 2, 0, 0]` | `X, value` plus optional override | `[-1, -1, 0, 1]` |

The edited graph keeps `pads` in `graph.input` and adds an initializer of the same name. ONNX Runtime lists that tensor under `get_overridable_initializers()` and warns that it cannot assume a constant width. That warning is expected in this experiment. Inspect `get_inputs()` to find required feeds. Preserving their declaration order matters when a caller binds arguments positionally.

For graph editing, read the [utility class](tools/tool.py) alongside its [usage examples](test_tool.py). The [original reading list](https://github.com/BBuf/onnx_learn/blob/b90c1e4ed59120242015dc3cac9a15b13892fb53/README.md) covers ONNX graph inspection, simplification and PyTorch tracing. This is a historical learning archive.

The [Zhihu reading guide](docs/zhihu-reading.md) pairs these examples with tutorials on PyTorch export, ONNX graph surgery and tracing a numerical mismatch to a single operator.
