# BentoML Test Suite

Comprehensive test suite for the BentoML project covering unit tests, integration tests, and end-to-end workflows.

## Test Structure

```
tests/
├── conftest.py              # Pytest fixtures and configuration
├── test_predict.py          # Unit tests for predict.py utilities
├── test_train_model.py      # Unit tests for train_model.py
├── test_service.py          # Integration tests for service.py
├── test_integration.py      # End-to-end integration tests
└── README.md               # This file
```

## Test Categories

### Unit Tests

**test_predict.py** - Tests for prediction utilities:
- `TestNeuralNetwork` - Neural network architecture tests
- `TestLoadArtifacts` - Model artifact loading tests
- `TestEncodeCategoricalFeatures` - Feature encoding tests
- `TestPredict` - Prediction function tests
- `TestIntegration` - Integration tests combining multiple functions

**test_train_model.py** - Tests for training pipeline:
- `TestGenerateSyntheticData` - Data generation tests
- `TestCreateCategoricalMappings` - Categorical mapping creation tests
- `TestEncodeCategoricalFeaturesTrain` - Training data encoding tests
- `TestNeuralNetworkTrain` - Neural network training tests
- `TestTrainModel` - Model training function tests
- `TestSaveArtifacts` - Artifact saving tests
- `TestIntegrationTraining` - Complete training pipeline tests

### Integration Tests

**test_service.py** - Tests for BentoML service:
- `TestModelServiceInitialization` - Service initialization tests
- `TestModelLoading` - Model loading and caching tests
- `TestProcessBatch` - Batch processing tests
- `TestPredictEndpoint` - Prediction endpoint tests
- `TestCacheManagement` - Cache management tests
- `TestHealthEndpoint` - Health check tests
- `TestEdgeCases` - Edge cases and error handling tests

### End-to-End Tests

**test_integration.py** - Complete workflow tests:
- `TestEndToEndPipeline` - Complete training to prediction workflows
- `TestMultiModelScenarios` - Multi-model management tests
- `TestRealWorldWorkflows` - Real-world usage simulations
- `TestErrorRecovery` - Error handling and recovery tests

## Running Tests

### Run All Tests

```bash
pytest
```

### Run Specific Test File

```bash
pytest tests/test_predict.py
pytest tests/test_service.py
```

### Run Specific Test Class

```bash
pytest tests/test_predict.py::TestNeuralNetwork
pytest tests/test_service.py::TestPredictEndpoint
```

### Run Specific Test Function

```bash
pytest tests/test_predict.py::TestNeuralNetwork::test_neural_network_initialization
```

### Run Tests by Marker

```bash
# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration

# Run only end-to-end tests
pytest -m e2e

# Run model-related tests
pytest -m model

# Run service tests
pytest -m service
```

### Run Tests in Parallel

```bash
# Run tests in parallel using 4 workers
pytest -n 4

# Run tests in parallel using auto-detected CPU count
pytest -n auto
```

### Run with Coverage Report

```bash
# Run with coverage
pytest --cov=. --cov-report=html

# View coverage report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
start htmlcov/index.html  # Windows
```

### Run Verbose Output

```bash
# Verbose output
pytest -v

# Extra verbose output
pytest -vv

# Show print statements
pytest -s
```

### Run Failed Tests Only

```bash
# Run only tests that failed in the last run
pytest --lf

# Run failed tests first, then others
pytest --ff
```

### Run with Timeout

```bash
# Set timeout for each test (in seconds)
pytest --timeout=60
```

## Test Fixtures

Common fixtures available in `conftest.py`:

- `sample_numeric_data` - Sample numeric features DataFrame
- `sample_categorical_data` - Sample categorical features DataFrame
- `sample_full_data` - Complete sample data with all features
- `sample_synthetic_data` - Larger synthetic dataset (100 samples)
- `categorical_mappings` - Pre-created label encoders
- `simple_neural_network` - Simple neural network model
- `temp_artifacts_dir` - Temporary directory with model artifacts
- `sample_prediction_input` - Single prediction input
- `batch_prediction_input` - Batch prediction input
- `trained_model_artifacts` - Fully trained model with artifacts
- `mock_service_environment` - Environment setup for service testing

## Coverage Goals

Target coverage metrics:
- Overall: 85%+
- Core modules (predict.py, train_model.py, service.py): 90%+

Current coverage can be viewed by running:
```bash
pytest --cov=. --cov-report=term-missing
```

## Continuous Integration

These tests are designed to run in CI/CD pipelines. Example configurations:

### GitHub Actions

```yaml
- name: Run tests
  run: |
    pip install -r requirements.txt
    pytest --cov=. --cov-report=xml

- name: Upload coverage
  uses: codecov/codecov-action@v3
  with:
    file: ./coverage.xml
```

## Adding New Tests

When adding new functionality:

1. **Write unit tests first** - Test individual functions in isolation
2. **Add integration tests** - Test interactions between components
3. **Consider edge cases** - Test error conditions and boundary cases
4. **Use appropriate fixtures** - Reuse existing fixtures when possible
5. **Add markers** - Mark tests with appropriate categories
6. **Document tests** - Add docstrings explaining what is being tested

Example test structure:

```python
class TestNewFeature:
    """Tests for new feature."""

    def test_basic_functionality(self):
        """Test basic functionality works as expected."""
        # Arrange
        input_data = create_test_data()

        # Act
        result = new_feature(input_data)

        # Assert
        assert result is not None
        assert result.status == "success"

    def test_error_handling(self):
        """Test error handling for invalid input."""
        with pytest.raises(ValueError):
            new_feature(invalid_data)

    def test_edge_case(self):
        """Test edge case with empty input."""
        result = new_feature([])
        assert result == []
```

## Troubleshooting

### Tests Fail Due to Missing Dependencies

```bash
pip install -r requirements.txt
```

### Tests Fail Due to Missing Artifacts

Some tests require trained models. These are created automatically by fixtures in `conftest.py`.

### Slow Tests

Use pytest-xdist for parallel execution:
```bash
pytest -n auto
```

### Coverage Not Generated

Ensure pytest-cov is installed:
```bash
pip install pytest-cov
```

## Additional Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Pytest Fixtures](https://docs.pytest.org/en/stable/fixture.html)
- [Pytest Coverage](https://pytest-cov.readthedocs.io/)
- [BentoML Documentation](https://docs.bentoml.org/)
