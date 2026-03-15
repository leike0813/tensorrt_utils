import tensorrt as trt
from .common import GiB


def build_tensorrt_engine(
        serialized_onnx_model,
        network_flags=None,
        builder_flags=None,
        builder_memory_limit=23,

):
    if network_flags is None:
        network_flags = []
    if builder_flags is None:
        builder_flags = []

    logger = trt.Logger(trt.Logger.VERBOSE)
    builder = trt.Builder(logger)

    _network_flag = 0
    for _flag in network_flags:
        _network_flag = _network_flag | (1 << int(_flag))
    network = builder.create_network(_network_flag)
    parser = trt.OnnxParser(network, logger)
    success = parser.parse(serialized_onnx_model.read())
    for idx in range(parser.num_errors):
        print(parser.get_error(idx))

    if not success:
        raise RuntimeError('Failed to parse onnx model')

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, GiB(builder_memory_limit))
    for _flag in builder_flags:
        config.set_flag(_flag)
    serialized_engine = builder.build_serialized_network(network, config)

    return serialized_engine