# Contributing to Hotel Assistant Model

Thank you for your interest in contributing to the Hotel Assistant Model project! This document provides guidelines for contributing to the project.

## Getting Started

### Development Setup

1. **Fork and Clone**
   ```bash
   git clone https://github.com/yourusername/hotel-assistant-model.git
   cd hotel-assistant-model
   ```

2. **Setup Development Environment**
   ```bash
   bash scripts/setup_environment.sh
   source venv/bin/activate
   pip install -e ".[dev]"
   ```

3. **Verify Installation**
   ```bash
   python -m pytest tests/
   ```

### Development Workflow

1. **Create a Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make Changes**
   - Follow the coding standards below
   - Add tests for new functionality
   - Update documentation as needed

3. **Test Your Changes**
   ```bash
   # Run tests
   python -m pytest tests/ -v
   
   # Run linting
   flake8 src/ tests/
   black src/ tests/
   isort src/ tests/
   
   # Test examples
   python examples/run_tests.py --model-path /path/to/test/model
   ```

4. **Commit and Push**
   ```bash
   git add .
   git commit -m "feat: add new feature"
   git push origin feature/your-feature-name
   ```

5. **Create Pull Request**
   - Open a PR against the main branch
   - Provide clear description of changes
   - Link any related issues

## Coding Standards

### Python Style

We follow [PEP 8](https://pep8.org/) with some modifications:

- **Line Length**: 88 characters (Black default)
- **Imports**: Use `isort` for import sorting
- **Formatting**: Use `black` for code formatting
- **Linting**: Use `flake8` for linting

### Code Organization

```python
# Good: Clear imports
import os
import sys
from typing import List, Dict, Optional

from transformers import AutoTokenizer
from hotel_assistant.utils import ModelConfig

# Good: Docstrings for all public functions
def extract_hotel_names(text: str) -> List[str]:
    """
    Extract hotel names from text using pattern matching.
    
    Args:
        text (str): Input text containing potential hotel names
        
    Returns:
        List[str]: List of extracted hotel names
    """
    # Implementation here
```

### Testing

- **Coverage**: Aim for >80% test coverage
- **Test Structure**: Use clear test names and docstrings
- **Fixtures**: Use pytest fixtures for common setup

```python
def test_hotel_name_extraction_with_valid_names():
    """Test that valid hotel names are correctly extracted."""
    tester = HotelAssistantTester("/test/model/path")
    text = "推荐您去北京天伦王朝酒店和锦江之星"
    
    hotels = tester.extract_hotel_names(text)
    
    assert len(hotels) == 2
    assert "北京天伦王朝酒店" in hotels
    assert "锦江之星" in hotels
```

## Types of Contributions

### 🐛 Bug Reports

When reporting bugs, please include:

- **Environment Details**: OS, Python version, GPU info
- **Model Information**: Model path, size, training details
- **Reproduction Steps**: Clear steps to reproduce the issue
- **Expected vs Actual Behavior**: What should happen vs what happens
- **Error Messages**: Full error traceback if applicable

**Bug Report Template:**
```markdown
## Bug Description
Brief description of the bug

## Environment
- OS: Ubuntu 22.04
- Python: 3.9.0
- PyTorch: 2.0.0
- CUDA: 11.8

## Reproduction Steps
1. Load model from path X
2. Run query Y
3. Observe error Z

## Expected Behavior
Should return hotel recommendations

## Actual Behavior
Returns empty list / throws error

## Error Message
```
Full error traceback here
```
```

### ✨ Feature Requests

For new features, please:

- **Check Existing Issues**: Search for similar requests
- **Provide Use Case**: Explain why this feature is needed
- **Propose Implementation**: Suggest how it could be implemented
- **Consider Backwards Compatibility**: How it affects existing code

### 🔧 Code Contributions

#### Adding New Features

1. **Model Testing Improvements**
   - New test modes or evaluation metrics
   - Better parameter validation
   - Performance optimizations

2. **Utility Functions**
   - Better error handling
   - Logging improvements
   - Configuration management

3. **Documentation**
   - Usage examples
   - Tutorial content
   - API documentation

#### Code Review Process

All contributions go through code review:

1. **Automated Checks**: CI runs tests, linting, and formatting
2. **Manual Review**: Maintainers review code quality and design
3. **Testing**: Verify functionality works as expected
4. **Documentation**: Ensure docs are updated appropriately

## Documentation

### Code Documentation

- **Docstrings**: All public functions need docstrings
- **Type Hints**: Use type hints for function parameters and returns
- **Comments**: Explain complex logic or business rules

### Project Documentation

- **README**: Keep main README up-to-date
- **API Reference**: Document all public APIs
- **Usage Guide**: Provide practical examples
- **Changelog**: Document significant changes

## Testing Guidelines

### Test Categories

1. **Unit Tests**: Test individual functions in isolation
2. **Integration Tests**: Test component interactions
3. **End-to-End Tests**: Test complete workflows
4. **Performance Tests**: Benchmark critical operations

### Test Data

- **Mock Data**: Use mock responses for unit tests
- **Test Models**: Small test models for integration tests
- **Real Models**: Full models for end-to-end tests (optional)

### Running Tests

```bash
# All tests
python -m pytest tests/

# Specific test file
python -m pytest tests/test_comprehensive.py

# With coverage
python -m pytest tests/ --cov=src/hotel_assistant --cov-report=html

# Performance tests (if model available)
python -m pytest tests/ --model-path /path/to/model --slow
```

## Release Process

### Version Numbering

We use [Semantic Versioning](https://semver.org/):

- **MAJOR.MINOR.PATCH** (e.g., 1.2.3)
- **MAJOR**: Breaking changes
- **MINOR**: New features (backwards compatible)
- **PATCH**: Bug fixes (backwards compatible)

### Release Checklist

- [ ] Update version in `setup.py` and `__init__.py`
- [ ] Update `CHANGELOG.md`
- [ ] Run full test suite
- [ ] Update documentation
- [ ] Create release tag
- [ ] Publish to PyPI (if applicable)

## Community Guidelines

### Code of Conduct

- **Be Respectful**: Treat all contributors with respect
- **Be Constructive**: Provide helpful feedback and suggestions
- **Be Patient**: Remember that everyone is learning
- **Be Inclusive**: Welcome contributors from all backgrounds

### Communication

- **GitHub Issues**: For bug reports and feature requests
- **GitHub Discussions**: For questions and general discussion
- **Pull Requests**: For code contributions
- **Email**: For private matters (security issues, etc.)

### Recognition

Contributors will be recognized in:

- **README**: Contributors section
- **Releases**: Changelog acknowledgments
- **Documentation**: Author credits where appropriate

## Getting Help

### Resources

- **Documentation**: Check the `docs/` directory
- **Examples**: Look at `examples/` for usage patterns
- **Tests**: Review `tests/` for expected behavior
- **Issues**: Search existing issues for solutions

### Questions

If you have questions:

1. **Check Documentation**: API reference and usage guide
2. **Search Issues**: Someone might have asked already
3. **Ask in Discussions**: For general questions
4. **Open an Issue**: For specific problems

## Thank You!

Your contributions help make this project better for everyone. Whether it's:

- 🐛 Reporting bugs
- 💡 Suggesting features  
- 📖 Improving documentation
- 🔧 Contributing code
- 🧪 Adding tests
- 🎨 Improving examples

Every contribution is valuable and appreciated!

---

**Happy Contributing! 🏨✨**