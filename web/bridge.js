// Linked by emcc. Rust keeps these four-dimensional f32 buffers alive while
// JSPI suspends the scanner for the worker's ONNX Runtime promise.
addToLibrary({
  predict_onnx__deps: ['$Asyncify', '$UTF8ToString'],
  predict_onnx__async: true,
  predict_onnx: (name, nameLen, input, shape, output, outputLen, values, expected) =>
    Asyncify.handleAsync(async () => {
      try {
        const dims = Array.from(HEAPU32.subarray(shape / 4, shape / 4 + 4));
        const count = dims.reduce((a, b) => a * b);
        const tensor = await Module['predict'](
          UTF8ToString(name, nameLen), HEAPF32.subarray(input / 4, input / 4 + count),
          dims, UTF8ToString(output, outputLen)
        );
        if (tensor.dims.length !== 4 || tensor.dims.some((n, i) => n !== HEAPU32[expected / 4 + i]) ||
            tensor.type !== 'float32' || tensor.data.length !== tensor.dims.reduce((a, b) => a * b)) {
          throw new Error('Unexpected prediction shape or type');
        }
        HEAPF32.set(tensor.data, values / 4);
        return 0;
      } catch (error) {
        Module['printErr'](error.message);
        return 1;
      }
    }),
});
