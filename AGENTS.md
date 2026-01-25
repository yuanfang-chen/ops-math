# AGENTS.md - ops-math Project Guidelines

This document provides guidelines for agentic coding assistants working on the ops-math repository. It covers build commands, linting, testing, and code style conventions.

## Build Commands

The primary build script is `build.sh` in the project root. It supports multiple build targets and configurations.

### Common Build Targets

```bash
# Build ophost library
bash build.sh --ophost -j16 -O3

# Build opapi library
bash build.sh --opapi -j16 -O3

# Build opgraph library
bash build.sh --opgraph -j16 -O3

# Build binary kernel
bash build.sh --opkernel --soc=ascend910b --ops=add,sub

# Build AICPU kernel
bash build.sh --opkernel_aicpu --soc=ascend910b --ops=add,sub

# Build run package with kernel binaries
bash build.sh --pkg --soc=ascend910b --ops=add_example -j16

# Build static library package
bash build.sh --pkg --static --soc=ascend910b

# Build experimental version
bash build.sh --pkg --experimental --soc=ascend910b
```

### Build Options

- `-j[n]`: Number of parallel compilation threads (default: 8)
- `-O[n]`: Optimization level (O0, O1, O2, O3)
- `--build-type=<Type>`: Build type (Release/Debug, default: Release)
- `--soc=<soc_version>`: Target Ascend SoC (e.g., ascend910b, ascend310p)
- `--ops=<op1,op2,...>`: Specific operators to compile (comma-separated)
- `--vendor_name=<name>`: Custom operator package vendor name (default: custom)
- `--asan`: Enable Address Sanitizer on host side
- `--valgrind`: Run unit tests with valgrind (disables ASAN and noexec)
- `--cov`: Enable code coverage for unit tests
- `--noexec`: Only compile unit tests, do not execute
- `--make_clean`: Clean build artifacts

### Full Usage

Run `bash build.sh --help` for complete option list.

## Test Commands

Unit tests are built and executed via `build.sh` with test-specific flags.

### Running Tests

```bash
# Build and run all unit tests
bash build.sh -u

# Build and run specific test suites
bash build.sh --ophost_test
bash build.sh --opapi_test
bash build.sh --opgraph_test
bash build.sh --opkernel_test
bash build.sh --opkernel_aicpu_test

# Compile tests but do not execute
bash build.sh --ophost_test --noexec

# Enable code coverage
bash build.sh --ophost_test --cov

# Run with valgrind (disables ASAN and noexec)
bash build.sh --ophost_test --valgrind

# Run example tests
bash build.sh --run_example add_example eager cust --vendor_name=custom
```

### Test Configuration

- Tests are located in `tests/ut/` directory
- Use Google Test framework (gtest)
- Coverage reports generated in `build/tests/ut/cov_report/`

## Linting and Formatting

### C++ Code Formatting

The project uses clang-format with a custom style based on Google style with modifications.

Configuration file: `.clang-format`

```bash
# Format a single file
clang-format -i -style=Google <file>

# Format all C++ files (example using find)
find . -name "*.h" -o -name "*.cpp" | xargs clang-format -i -style=Google
```

Key style rules from `.clang-format`:
- BasedOnStyle: Google
- ColumnLimit: 120
- AccessModifierOffset: -4
- IndentWidth: 4
- UseTab: Never
- PointerAlignment: Left
- SortIncludes: false
- Brace wrapping: AfterFunction: true, AfterEnum: true

### Static Analysis

No project-specific clang-tidy configuration found. Follow general C++ best practices.

### Python Code Style

Python scripts follow PEP 8 conventions. Use `black` or `autopep8` if available, but no project-specific formatter configuration found.

## Code Style Guidelines

### C++ Style

#### File Organization
- Header files use `.h` extension, source files `.cpp`
- Header guards: `#ifndef MATH_COMMON_ONNX_COMMON_H`, `#define MATH_COMMON_ONNX_COMMON_H`
- Include order: Standard library headers, third-party headers, project headers

#### Naming Conventions
- **Classes and Structs**: PascalCase (e.g., `AddExample`, `TensorDesc`)
- **Functions and Methods**: PascalCase (e.g., `GetShapeSize`, `CreateAclTensor`)
- **Variables**: snake_case (e.g., `self_device_addr`, `out_shape`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `ACL_SUCCESS`)
- **Macros**: UPPER_SNAKE_CASE (e.g., `CHECK_RET`, `LOG_PRINT`)
- **Namespaces**: lowercase (e.g., `domi`, `l0op`)

#### Indentation and Spacing
- 4 spaces per indentation level (no tabs)
- Pointer alignment: `T* ptr` (left-aligned)
- References: `T& ref`
- Operator spacing: Follow Google style

#### Error Handling
- Use `CHECK_RET` macro for error checking (see examples)
- Return error codes or use exceptions as appropriate
- Log errors using `LOG_PRINT` or project logging utilities

#### Comments
- Use `//` for single-line comments
- Use `/* */` for multi-line comments
- File headers include copyright and license information
- Doxygen-style comments for public APIs: `/*! \brief ... */`

#### Example Code Structure
```cpp
namespace domi {
template <typename T>
inline std::string GetOpName(const T& op) {
    ge::AscendString op_ascend_name;
    ge::graphStatus ret = op.GetName(op_ascend_name);
    if (ret != ge::GRAPH_SUCCESS) {
        std::string op_name = "None";
        return op_name;
    }
    return op_ascend_name.GetString();
}
} // namespace domi
```

### Python Style

- Follow PEP 8 guidelines
- Use 4 spaces per indentation level
- Imports: standard library, third-party, local (separated by blank line)
- Naming: snake_case for functions/variables, PascalCase for classes
- Docstrings: Use triple quotes with appropriate formatting

## Project Structure

Key directories:
- `common/`: Common headers and source files
- `math/`, `conversion/`, `random/`: Operator categories
- `tests/`: Test files and unit tests
- `scripts/`: Build and utility scripts
- `cmake/`: CMake configuration files
- `examples/`: Example code and tutorials

Each operator directory contains:
- `op_host/`: Operator definition and Tiling implementation
- `op_kernel/`: Kernel implementation
- `tests/`: Operator-specific tests
- `README.md`: Operator documentation
- `CMakeLists.txt`: Build configuration

## Development Workflow

1. **Environment Setup**: Follow QUICKSTART.md for Docker or WebIDE setup
2. **Build**: Use `build.sh` with appropriate target and SOC
3. **Test**: Run unit tests with `-u` or specific test targets
4. **Format**: Apply clang-format before committing
5. **Verify**: Ensure all tests pass and code compiles without warnings

## CI/CD Integration

- CI runs compilation, static checks, UT tests, and smoke tests
- Trigger CI by commenting `compile` on PR
- Code must pass all CI checks before merging

## Additional Resources

- [C++ Coding Standards](https://gitcode.com/cann/community/blob/master/contributor/coding-standards/C++%20Coding%20standards.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Quick Start Guide](QUICKSTART.md)
- [Project Documentation](docs/)

## Notes for Agentic Assistants

- Always check for existing patterns in similar files before making changes
- Follow the established naming and formatting conventions
- Run tests after making changes (use `-u` flag)
- Use `--noexec` to compile tests quickly without execution
- Verify changes with `build.sh` appropriate target before finalizing
- No Cursor rules (`.cursor/rules/`) or Copilot instructions (`.github/copilot-instructions.md`) found in repository

---

*Last updated: 2025-01-25*