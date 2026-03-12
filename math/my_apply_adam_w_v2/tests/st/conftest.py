"""
pytest 配置文件

配置测试环境、钩子函数、共享 fixtures
"""
import pytest
import sys
from pathlib import Path


def pytest_addoption(parser):
    """添加命令行选项"""
    parser.addoption(
        "--device",
        action="store",
        default="0",
        help="NPU device ID (default: 0)"
    )
    
    parser.addoption(
        "--mock",
        action="store_true",
        default=False,
        help="Run tests in mock mode (without NPU)"
    )


def pytest_configure(config):
    """pytest 配置钩子"""
    # 注册自定义标记
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "npu: marks tests that require NPU device"
    )
    config.addinivalue_line(
        "markers", "phase1: marks Phase 1 tests"
    )
    config.addinivalue_line(
        "markers", "phase2: marks Phase 2 tests"
    )
    config.addinivalue_line(
        "markers", "phase3: marks Phase 3 tests"
    )


def pytest_collection_modifyitems(config, items):
    """修改测试集合"""
    # 根据 --mock 选项跳过需要 NPU 的测试
    if config.getoption("--mock"):
        skip_npu = pytest.mark.skip(reason="NPU tests skipped in mock mode")
        for item in items:
            if "npu" in item.keywords:
                item.add_marker(skip_npu)


@pytest.fixture(scope="session")
def device_id(request):
    """获取设备 ID"""
    return request.config.getoption("--device")


@pytest.fixture(scope="session")
def mock_mode(request):
    """检查是否为 mock 模式"""
    return request.config.getoption("--mock")


@pytest.fixture(scope="session")
def test_data_dir():
    """获取测试数据目录"""
    return Path(__file__).parent / 'test_data'


@pytest.fixture(scope="session")
def ensure_test_data(test_data_dir):
    """确保测试数据已生成"""
    if not test_data_dir.exists():
        import subprocess
        print(f"Test data not found, generating...")
        generate_script = Path(__file__).parent / 'generate_test_data.py'
        result = subprocess.run(
            [sys.executable, str(generate_script)],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            pytest.fail(f"Failed to generate test data:\n{result.stderr}")
        print("Test data generated successfully")
    return test_data_dir
