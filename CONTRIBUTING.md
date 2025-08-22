# 🤝 Contributing to FLUX Edge Optimization Framework

Thank you for your interest in contributing to FLUX Edge Optimization Framework! This document provides guidelines and information for contributors.

## 🌟 **Why Contribute?**

- **🔬 Research Impact**: Your contributions will be used by researchers worldwide
- **📱 Production Use**: Help optimize AI models for edge devices globally
- **🚀 Career Growth**: Build your portfolio with cutting-edge ML optimization
- **🤝 Community**: Join a community of ML engineers and researchers

## 📋 **Table of Contents**

- [🌟 Why Contribute?](#-why-contribute)
- [🚀 Quick Start](#-quick-start)
- [🔧 Development Setup](#-development-setup)
- [📝 Code Style](#-code-style)
- [🧪 Testing](#-testing)
- [📚 Documentation](#-documentation)
- [🔀 Pull Request Process](#-pull-request-process)
- [🐛 Bug Reports](#-bug-reports)
- [💡 Feature Requests](#-feature-requests)
- [🏆 Recognition](#-recognition)

## 🚀 **Quick Start**

1. **Fork** the repository
2. **Clone** your fork locally
3. **Create** a feature branch
4. **Make** your changes
5. **Test** your changes
6. **Submit** a pull request

## 🔧 **Development Setup**

### **Prerequisites**
- Python 3.10+
- Git
- pip or conda

### **Local Setup**
```bash
# Fork and clone
git clone https://github.com/YOUR_USERNAME/flux-edge-optimization.git
cd flux-edge-optimization

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

### **Development Dependencies**
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Or install specific groups
pip install -e ".[dev,test,docs]"
```

## 📝 **Code Style**

### **Python Style Guide**
We follow [PEP 8](https://pep8.org/) with some modifications:

- **Line length**: 88 characters (Black formatter)
- **Import sorting**: isort
- **Type hints**: Required for public APIs
- **Docstrings**: Google style

### **Formatting Tools**
```bash
# Auto-format code
black src/ tests/
isort src/ tests/

# Lint code
flake8 src/ tests/
mypy src/

# Check all at once
pre-commit run --all-files
```

### **Code Examples**

#### **Good: Proper Type Hints and Docstrings**
```python
from typing import Optional, Tuple, Dict
import torch
import torch.nn as nn

class Optimizer:
    """Neural network optimization engine.
    
    This class provides methods for optimizing neural networks
    using various pruning and compression techniques.
    
    Args:
        model: The neural network model to optimize
        device: Target device for optimization
        
    Example:
        >>> optimizer = Optimizer(model, device="cuda")
        >>> optimized = optimizer.prune(sparsity=0.5)
    """
    
    def __init__(self, model: nn.Module, device: str = "cuda") -> None:
        self.model = model
        self.device = device
    
    def prune(self, sparsity: float) -> nn.Module:
        """Prune the model to achieve target sparsity.
        
        Args:
            sparsity: Target sparsity ratio (0.0 to 1.0)
            
        Returns:
            Pruned model with target sparsity
            
        Raises:
            ValueError: If sparsity is not in valid range
        """
        if not 0.0 <= sparsity <= 1.0:
            raise ValueError("Sparsity must be between 0.0 and 1.0")
        
        # Implementation here
        return self.model
```

#### **Bad: Missing Type Hints and Poor Documentation**
```python
class Optimizer:
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = device
    
    def prune(self, sparsity):
        # Prune model
        return self.model
```

## 🧪 **Testing**

### **Running Tests**
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test files
pytest tests/test_pruning.py

# Run tests in parallel
pytest -n auto

# Run only fast tests
pytest -m "not slow"
```

### **Writing Tests**
```python
import pytest
import torch
from flux_edge_optimization import IterativePruner

class TestIterativePruner:
    """Test suite for IterativePruner class."""
    
    @pytest.fixture
    def sample_model(self):
        """Create a sample model for testing."""
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20),
            torch.nn.ReLU(),
            torch.nn.Linear(20, 5)
        )
        return model
    
    @pytest.fixture
    def pruner(self, sample_model):
        """Create a pruner instance for testing."""
        return IterativePruner(sample_model)
    
    def test_pruner_initialization(self, pruner, sample_model):
        """Test pruner initialization."""
        assert pruner.model is sample_model
        assert pruner.device == "cpu"
    
    def test_prune_with_valid_sparsity(self, pruner):
        """Test pruning with valid sparsity values."""
        result = pruner.prune(target_sparsity=0.5)
        assert result is not None
    
    @pytest.mark.parametrize("invalid_sparsity", [-0.1, 1.1, "invalid"])
    def test_prune_with_invalid_sparsity(self, pruner, invalid_sparsity):
        """Test pruning with invalid sparsity values."""
        with pytest.raises(ValueError):
            pruner.prune(target_sparsity=invalid_sparsity)
```

### **Test Categories**
- **Unit Tests**: Test individual functions and classes
- **Integration Tests**: Test component interactions
- **Performance Tests**: Test optimization effectiveness
- **Edge Case Tests**: Test boundary conditions

## 📚 **Documentation**

### **Documentation Standards**
- **Clear and concise** explanations
- **Code examples** for all public APIs
- **Visual aids** (diagrams, charts) when helpful
- **Regular updates** with code changes

### **Building Documentation**
```bash
# Install documentation dependencies
pip install -e ".[docs]"

# Build HTML documentation
cd docs
make html

# Serve locally
python -m http.server 8000
```

### **Documentation Structure**
```
docs/
├── user_guide.md          # User tutorials and guides
├── api_reference.md       # API documentation
├── examples.md            # Usage examples
├── benchmarks.md          # Performance benchmarks
├── contributing.md        # This file
└── images/               # Documentation images
```

## 🔀 **Pull Request Process**

### **Before Submitting**
1. **Ensure tests pass** locally
2. **Update documentation** if needed
3. **Add type hints** for new functions
4. **Write tests** for new features
5. **Update changelog** if applicable

### **Pull Request Template**
```markdown
## 📝 Description
Brief description of changes

## 🔧 Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## 🧪 Testing
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Performance tests pass

## 📚 Documentation
- [ ] Updated user guide
- [ ] Updated API reference
- [ ] Added examples

## 🔍 Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Tests added/updated
- [ ] Documentation updated
```

### **Review Process**
1. **Automated checks** must pass
2. **Code review** by maintainers
3. **Address feedback** and make changes
4. **Maintainer approval** required
5. **Merge** after approval

## 🐛 **Bug Reports**

### **Bug Report Template**
```markdown
## 🐛 Bug Description
Clear description of the bug

## 🔍 Steps to Reproduce
1. Step 1
2. Step 2
3. Step 3

## 💻 Environment
- OS: [e.g., Ubuntu 20.04]
- Python: [e.g., 3.10.0]
- Package version: [e.g., 1.0.0]

## 📋 Expected vs Actual Behavior
**Expected**: What should happen
**Actual**: What actually happens

## 📊 Additional Information
Screenshots, logs, or other relevant information
```

## 💡 **Feature Requests**

### **Feature Request Template**
```markdown
## 🚀 Feature Description
Clear description of the requested feature

## 🎯 Use Case
Why is this feature needed?

## 💡 Proposed Solution
How should this feature work?

## 🔍 Alternatives Considered
Other approaches that were considered

## 📚 Additional Context
Any other relevant information
```

## 🏆 **Recognition**

### **Contributor Levels**
- **🌱 New Contributor**: First contribution
- **🥉 Bronze Contributor**: 5+ contributions
- **🥈 Silver Contributor**: 20+ contributions
- **🥇 Gold Contributor**: 50+ contributions
- **💎 Diamond Contributor**: 100+ contributions

### **Recognition Benefits**
- **Profile badge** on GitHub
- **Contributor list** in README
- **Special mentions** in release notes
- **Invitation** to maintainer team (for active contributors)

## 📞 **Getting Help**

### **Communication Channels**
- **GitHub Issues**: For bugs and feature requests
- **GitHub Discussions**: For questions and general discussion
- **Discord**: For real-time chat and support

### **Resources**
- **Documentation**: [docs/](docs/) directory
- **Examples**: [examples/](examples/) directory
- **Tests**: [tests/](tests/) directory for usage examples

## 🙏 **Thank You**

Thank you for contributing to FLUX Edge Optimization Framework! Your contributions help make AI more accessible on edge devices worldwide.

---

**Remember**: Every contribution, no matter how small, makes a difference! 🚀
