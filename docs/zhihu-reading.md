# Reading ONNX graphs with the examples in this repository

## Build and export a graph

Start with the [opset 11 Pad example](../onnxapi/creat_onnx_example.py) and the [PyTorch Reshape export](../convert2onnx/pytorch2onnx_resize.py). Inspect the node inputs, initializers and tensor shapes in each graph.

- [使用ONNX部署深度学习和传统机器学习模型](https://zhuanlan.zhihu.com/p/86867138) compares ONNX and PMML, then takes a traditional machine-learning model and a neural network through deployment. The two examples show why a runtime needs to know the operator domain as well as the file format.
- [ONNX 基础知识](https://zhuanlan.zhihu.com/p/686126692) walks through protobuf messages, opsets and concrete graphs. Use the schema examples to identify which parts of the Pad model describe its inputs and which carry data.
- [模型部署入门教程（一）：模型部署简介](https://zhuanlan.zhihu.com/p/477743341) takes a super-resolution model from PyTorch through ONNX into ONNX Runtime. [Part two](https://zhuanlan.zhihu.com/p/479290520) changes a fixed scale factor to a runtime input and follows the resulting export problem. Compare this with the literal output dimensions in the repository's Reshape example.
- [模型部署入门教程（三）：PyTorch 转 ONNX 详解](https://zhuanlan.zhihu.com/p/498425043) traces the historical TorchScript exporter from a PyTorch operator to its ONNX symbolic function. [Part four](https://zhuanlan.zhihu.com/p/513387413) shows how to add a symbolic for an ATen operator and how to represent a custom operator. Both tutorials are by 周弈帆 for OpenMMLab.
- [将 PyTorch 模型导出到 ONNX 的详细教程](https://zhuanlan.zhihu.com/p/1960448096744998023) introduces the Dynamo exporter and works through a small classifier example. Read it alongside the TorchScript articles when comparing export APIs across PyTorch versions.

## Edit a graph and check the rewrite

The local [graph editing utilities](../tools/tool.py) and [usage examples](../test_tool.py) are a starting point for applying the techniques below.

- [模型部署入门教程（五）：ONNX 模型的修改与调试](https://zhuanlan.zhihu.com/p/516920606) builds a graph with the ONNX Python API, edits it and extracts a submodel. Follow the tensor names across the cut to identify the new inputs and outputs.
- [ONNX GraphSurgeon 实践小结](https://zhuanlan.zhihu.com/p/722005205) follows a model through the importer, intermediate representation and exporter, including constant folding. [GraphSurgeon 增删节点与提取子图的实例](https://zhuanlan.zhihu.com/p/709656548) works through the edits themselves.
- [ONNXRuntime 之计算图优化](https://zhuanlan.zhihu.com/p/685184373) distinguishes whole-graph transformers from individual rewrite rules. Read the selector/action example to see where matching ends and graph mutation begins.
- [Onnxsim 源码解读](https://zhuanlan.zhihu.com/p/2056334062881608461) starts at Python's `simplify()`, follows the implementation of constant folding and covers numerical checks after simplification.
- [我做了一个迷你版 ONNX Runtime，终于把图优化看懂了](https://zhuanlan.zhihu.com/p/2023897504089941540) places constant folding inside a small runtime's optimization pipeline. Compare the implementation with the production transformer interfaces above.

## Find the first wrong value or shape

- [模型部署入门教程（六）：实现 PyTorch-ONNX 精度对齐工具](https://zhuanlan.zhihu.com/p/543973749) instruments selected operators, extracts a debugging model and compares intermediate outputs. This is useful when a graph passes the structural checker but two runtimes produce different values.
- [TransformerEncoder 导出 ONNX 问题解决](https://zhuanlan.zhihu.com/p/20671957820) reproduces an export that captured the example sequence length. Run a second length to expose the error and inspect where the dimension was fixed.
- [记一个 PyTorch 导出 ONNX 的问题](https://zhuanlan.zhihu.com/p/714356651) narrows a graph neural network's numerical mismatch to `scatter_add` by comparing intermediate values. Follow the failing operator in isolation after locating the first discrepancy in the larger graph.
