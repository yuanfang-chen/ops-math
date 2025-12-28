import onnx
import os
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto

def export_repeatwithpad():
    # Create three input (ValueInfoProto)
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, (3, 10, 63))
    repeats = helper.make_tensor_value_info('repeats', TensorProto.INT32, (10, ))
    pad_value = helper.make_tensor_value_info('pad_value', TensorProto.FLOAT, (1, ))
  
    # Create one output (ValueInfoProto)
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [3, 50, 63])

    node = helper.make_node(
        'RepeatWithPad',
        inputs=['x', 'repeats', 'pad_value'],
        outputs=['y'],
        capacity=50,
        axis=1)

    graph_def = helper.make_graph(
        [node],
        'test_repeatwithpad',
        [x, repeats, pad_value],
        [y])

    # Create the model (ModelProto)
    model_def = helper.make_model(graph_def, producer_name='onnx-parser_test')
    model_def.opset_import[0].version = 11
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model_def, current_patch + "/test_repeatwithpad_onnx_case1.onnx")

if __name__ == '__main__':
    export_repeatwithpad()

