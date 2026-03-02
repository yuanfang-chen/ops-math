"""
Phase 3 Performance Unit Test for MyApplyAdamW Optimized Implementation
"""

import numpy as np
import pytest
from base_op_test import BaseOpTest
from ascend.testing import AscendTestCase
from tests.common.generate_inputs import generate_input
from tests.common.assertions import assert_np_allclose
from functools import partial
import os


def adamw_update_numpy(var, m, v, grad, lr, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
    """
    Numpy reference implementation of AdamW update.
    Formula:
        m_new = beta1 * m + (1 - beta1) * grad
        v_new = beta2 * v + (1 - beta2) * grad^2
        var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
    """
    m_new = beta1 * m + (1 - beta1) * grad
    v_new = beta2 * v + (1 - beta2) * grad**2
    var_new = var - lr * (m_new / (np.sqrt(v_new) + epsilon) + weight_decay * var)
    
    return var_new, m_new, v_new


class TestMyApplyAdamWPerformanceOptimized(BaseOpTest):
    def setup_class(self):
        self.op_name = 'MyApplyAdamW'
        self.grad_name = 'MyApplyAdamW'

    def generate_inputs(self, raw_dict):
        """
        Generates inputs based on test spec
        """
        shape = tuple(raw_dict['var_shape'])
        dtype = raw_dict['var_dtype']
        
        # Generate random inputs
        var_np = np.random.uniform(-1, 1, shape).astype(dtype)
        m_np = np.random.uniform(-0.1, 0.1, shape).astype(dtype)  # Small momemtum values
        v_np = np.random.uniform(0.01, 0.5, shape).astype(dtype)  # Positive variance values
        grad_np = np.random.uniform(-0.5, 0.5, shape).astype(dtype)  # Gradients
        
        inputs = dict()
        inputs['var'] = var_np
        inputs['m'] = m_np
        inputs['v'] = v_np
        inputs['grad'] = grad_np
        
        return inputs

    def cal_output(self, inputs, attrs, *args, **kwargs):
        """
        Calculate output using the OP, for the performance optimized implementation
        """
        # Call the op
        var, m, v, grad = inputs['var'], inputs['m'], inputs['v'], inputs['grad']
        lr = attrs['lr']
        beta1 = attrs.get('beta1', 0.9)
        beta2 = attrs.get('beta2', 0.999)
        epsilon = attrs.get('epsilon', 1e-8)
        weight_decay = attrs.get('weight_decay', 0.01)
        
        import acl
        from tests.common.acl_nn_mock import acl_instance
        var, m, v = acl_instance.my_apply_adam_w(var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay)
        
        return [var, m, v]

    def cal_expect(self, inputs, attrs, *args, **kwargs):
        """
        Calculate expected results using numpy reference implementation
        """
        var, m, v, grad = inputs['var'], inputs['m'], inputs['v'], inputs['grad']
        
        lr = attrs['lr']
        beta1 = attrs.get('beta1', 0.9)
        beta2 = attrs.get('beta2', 0.999)
        epsilon = attrs.get('epsilon', 1e-8)
        weight_decay = attrs.get('weight_decay', 0.01)
        
        var_new, m_new, v_new = adamw_update_numpy(var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay)
        
        return [var_new, m_new, v_new]


def build_performance_test_cases():
    """Build phase 3 performance test cases"""
    
    # Define various size scenarios and datatypes for full coverage
    cases = [
        # Small size test cases - cover tail processing
        {
            'var_shape': [8, 8],
            'var_dtype': np.float16,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'Small shape float16',
            'th_dict': {'rtol': 1e-3, 'atol': 1e-3}
        },
        {
            'var_shape': [128],
            'var_dtype': np.float32,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'Small shape float32',
            'th_dict': {'rtol': 1e-5, 'atol': 1e-5}
        },
        {
            'var_shape': [32, 32],
            'var_dtype': np.float16,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'Medium shape float16',
            'th_dict': {'rtol': 1e-3, 'atol': 1e-3}
        },
        # Larger size test cases - cover mid scenario and performance improvements
        {
            'var_shape': [512, 512],
            'var_dtype': np.float32,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'Large shape float32 performance test',
            'th_dict': {'rtol': 1e-5, 'atol': 1e-5}
        },
        {
            'var_shape': [1024, 256],
            'var_dtype': np.float16,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'Larger shape float16 performance test',
            'th_dict': {'rtol': 1e-3, 'atol': 1e-3}
        },
        # Edge cases and performance boundary test
        {
            'var_shape': [4, 1024],
            'var_dtype': np.bfloat16,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'bf16 datatype test',
            'th_dict': {'rtol': 4e-3, 'atol': 4e-3}  # bf16 has lower precision
        },
        # Full range size covering all tiling scenarios
        {
            'var_shape': [16384, 64],  # Large array that fully triggers optimization
            'var_dtype': np.float32,
            'lr': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 0.01,
            'desc': 'Max performance with large input',
            'th_dict': {'rtol': 1e-5, 'atol': 1e-5}
        },
        # Test with different hyperparameters for performance stability
        {
            'var_shape': [1024, 128],
            'var_dtype': np.float16,
            'lr': 0.01,
            'beta1': 0.8,
            'beta2': 0.99,
            'epsilon': 1e-6,
            'weight_decay': 0.1,
            'desc': 'Custom hyperparams stability test',
            'th_dict': {'rtol': 1e-3, 'atol': 1e-3}
        }
    ]
    
    return cases


@pytest.mark.parametrize("case", build_performance_test_cases())
def test_apply_adamw_case(case):
    """Parameterized test function"""
    test_case = TestMyApplyAdamWPerformanceOptimized()
    
    attrs = {
        'lr': case['lr'],
        'beta1': case['beta1'],
        'beta2': case['beta2'],
        'epsilon': case['epsilon'],
        'weight_decay': case['weight_decay']
    }
    
    inputs = test_case.generate_inputs(case)
    
    expect = test_case.cal_expect(inputs, attrs)
    result = test_case.cal_output(inputs, attrs)
    
    th_dict = case.get('th_dict', {'rtol': 1e-5, 'atol': 1e-5})
    
    assert_np_allclose(result[0], expect[0], **th_dict, err_msg=f'Test failed for case {case["desc"]}: var tensor mismatch')
    assert_np_allclose(result[1], expect[1], **th_dict, err_msg=f'Test failed for case {case["desc"]}: m tensor mismatch')
    assert_np_allclose(result[2], expect[2], **th_dict, err_msg=f'Test failed for case {case["desc"]}: v tensor mismatch')


if __name__ == "__main__":
    """
    Direct execution tests for development
    """
    # Simple test cases for dev verification
    basic_case = {
        'var_shape': [16, 16],
        'var_dtype': np.float16,
        'lr': 0.001,
        'beta1': 0.9,
        'beta2': 0.999,
        'epsilon': 1e-8,
        'weight_decay': 0.01,
        'desc': 'Basic functionality test',
        'th_dict': {'rtol': 1e-3, 'atol': 1e-3}
    }

    attrs = {
        'lr': basic_case['lr'],
        'beta1': basic_case['beta1'],
        'beta2': basic_case['beta2'],
        'epsilon': basic_case['epsilon'],
        'weight_decay': basic_case['weight_decay']
    }
    
    test_case = TestMyApplyAdamWPerformanceOptimized()
    inputs = test_case.generate_inputs(basic_case)
    
    expect = test_case.cal_expect(inputs, attrs)
    result = test_case.cal_output(inputs, attrs)
    
    th_dict = basic_case.get('th_dict', {'rtol': 1e-5, 'atol': 1e-5})
    
    print(f"Testing: {basic_case['desc']}")
    assert_np_allclose(result[0], expect[0], **th_dict)
    assert_np_allclose(result[1], expect[1], **th_dict)
    assert_np_allclose(result[2], expect[2], **th_dict)
    print("All tests passed!")