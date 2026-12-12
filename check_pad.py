"""Inspect Pad-11 input order and execute the same graph before and after editing."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from onnxapi.creat_onnx_example import model_def
from tools.tool import Tool


def run(tool, values, expected_names):
    onnx.checker.check_model(tool.model, full_check=True)
    assert tool.get_input_names() == expected_names
    session = ort.InferenceSession(
        tool.model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    assert [x.name for x in session.get_inputs()] == expected_names
    return session.run(["Y"], {name: values[name] for name in expected_names})[0]


def check(folder):
    original = folder / "pad.onnx"
    onnx.save(model_def, original)
    tool = Tool(original)
    x = np.arange(6, dtype=np.float32).reshape(3, 2)
    values = {
        "X": x,
        "pads": np.array([0, 1, 0, 1], dtype=np.int64),
        "value": np.array(-1, dtype=np.float32),
    }
    expected = np.pad(x, ((0, 0), (1, 1)), constant_values=-1)
    actual = run(tool, values, ["X", "pads", "value"])
    np.testing.assert_array_equal(actual, expected)
    print("Runtime inputs:", tool.get_input_names())
    print(actual)

    # An initializer can still appear in graph.input as an overridable default.
    # Only the remaining required feeds belong in the positional input list.
    tool.model.graph.initializer.append(numpy_helper.from_array(values["pads"], "pads"))
    edited = folder / "pad_with_default.onnx"
    tool.export(edited)
    reloaded = Tool(edited)
    result = run(reloaded, values, ["X", "value"])
    np.testing.assert_array_equal(result, expected)
    print("Required inputs after saving and reloading:", reloaded.get_input_names())

    # A graph with a default pad width still accepts an explicit override.
    values["pads"] = np.array([0, 2, 0, 0], dtype=np.int64)
    session = ort.InferenceSession(str(edited), providers=["CPUExecutionProvider"])
    assert [x.name for x in session.get_overridable_initializers()] == ["pads"]
    override = session.run(["Y"], values)[0]
    np.testing.assert_array_equal(override, np.pad(x, ((0, 0), (2, 0)), constant_values=-1))
    print("Overridden first row:", override[0])


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
