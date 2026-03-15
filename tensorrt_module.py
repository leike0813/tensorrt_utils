import os
from io import BufferedIOBase
import torch
import torch.nn as nn
import tensorrt as trt
from cuda import cudart

from .common import cuda_call
from .torch_tensorrt import (
    trt_version,
    torch_dtype_from_trt,
    torch_device_from_trt
)


class TRTModule(nn.Module):
    def __init__(self, engine_path_or_buffer, **kwargs):
        super().__init__()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        if isinstance(engine_path_or_buffer, (str, os.PathLike)):
            with open(engine_path_or_buffer, 'rb') as f:
                self.engine = self.runtime.deserialize_cuda_engine(f.read())
        elif isinstance(engine_path_or_buffer, BufferedIOBase):
            self.engine = self.runtime.deserialize_cuda_engine(engine_path_or_buffer.read())

        self.input_names = []
        self.output_names = []
        tensor_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        for name in tensor_names:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self.context = self.engine.create_execution_context()
        self.stream = cuda_call(cudart.cudaStreamCreate())


    def _forward_pre_10(self, *inputs):
        bindings = [None] * (len(self.input_names) + len(self.output_names))

        for i, input_name in enumerate(self.input_names):
            idx = self.engine.get_binding_index(input_name)
            self.context.set_binding_shape(idx, tuple(inputs[i].shape))
            bindings[idx] = inputs[i].contiguous().data_ptr()

        outputs = [None] * len(self.output_names)
        for i, output_name in enumerate(self.output_names):
            idx = self.engine.get_binding_index(output_name)
            dtype = torch_dtype_from_trt(self.engine.get_binding_dtype(idx))
            shape = tuple(self.context.get_binding_shape(idx))
            device = torch_device_from_trt(self.engine.get_location(idx))
            output = torch.empty(size=shape, dtype=dtype, device=device)
            outputs[i] = output
            bindings[idx] = output.data_ptr()

        self.context.execute_async_v2(bindings, self.stream)

        outputs = tuple(outputs)
        if len(outputs) == 1:
            outputs = outputs[0]

        return outputs

    def _forward_post_10(self, *inputs):
        for i, input_name in enumerate(self.input_names):
            self.context.set_tensor_address(input_name, inputs[i].contiguous().data_ptr())
            self.context.set_input_shape(input_name, tuple(inputs[i].shape))

        # execute
        outputs = [None] * len(self.output_names)
        for i, output_name in enumerate(self.output_names):
            dtype = torch_dtype_from_trt(self.engine.get_tensor_dtype(output_name))
            shape = tuple(self.context.get_tensor_shape(output_name))
            device = torch_device_from_trt(self.engine.get_tensor_location(output_name))
            output = torch.empty(size=shape, dtype=dtype, device=device)
            outputs[i] = output
            self.context.set_tensor_address(output_name, output.data_ptr())

        self.context.execute_async_v3(self.stream)

        outputs = tuple(outputs)
        if len(outputs) == 1:
            outputs = outputs[0]

        return outputs

    def forward(self, *inputs):
        if trt_version() < "10.0":
            return self._forward_pre_10(*inputs)
        else:
            return self._forward_post_10(*inputs)