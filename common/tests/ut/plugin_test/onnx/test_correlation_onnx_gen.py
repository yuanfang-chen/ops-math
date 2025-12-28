import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto

def CorrelationOnnxGen():
    data = helper.make_tensor_value_info('data', TensorProto.FLOAT,
                                           [1, 32, 5, 5])
    kernel = helper.make_tensor_value_info('kernel', TensorProto.FLOAT, [1, 32, 29, 29])
    output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 1, 25, 25])

    # Create a node
    node_def = helper.make_node(
        'Corr',
        ['data','kernel' ],
        ['output'],
        groups=1,
    )

    # Create the graph (GraphProto)
    graph_def = helper.make_graph(
        [node_def],
        'test-Correlation',
        inputs=[kernel,data],
        outputs=[output],
    )

    model_def = helper.make_model(graph_def, producer_name='Correlation-onnx')
    model_def.opset_import[0].version = 11
    
    onnx.save(model_def, "./test_CorrelationOnnxGen_case_1.onnx")
    onnx.checker.check_model(model_def)
    
if __name__ == '__main__':
    CorrelationOnnxGen()
    