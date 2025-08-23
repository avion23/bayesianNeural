# Architecture Refactoring Implementation Plan

## 🎯 Goal: Separate Implementation, CLI, and Orchestration Layers

### Current Issues:
- CLI logic mixed with training implementation in train.py
- CMA-ES duplicates training logic instead of using train.py
- Hardcoded asset names instead of flexible file-based approach
- Grokking as "mode" instead of training parameter

### Target Architecture:
```
CLI Layer (cli.py) 
    ↓ calls
Implementation Layer (train.py + src/training/)
    ↑ used by  
Orchestration Layer (cma_optimize.py)
```

## 📋 Detailed Implementation Steps

### Phase 1: Core Extraction
1. **Extract pure training function** from `train.py`
   - Remove CLI argument parsing
   - Create `run_training(config, asset_files, grokking=False)` function
   - Return structured `TrainingResult` object
   - No prints to console - return all data in result

2. **Create TrainingResult class**
   - Container for model, metrics, history, config
   - Save/load methods for persistence
   - Clean API for accessing results

3. **Move configuration management** 
   - Create `src/training/config.py`
   - `get_default_config()` function
   - Configuration validation and merging logic

### Phase 2: CLI Interface
1. **Create cli.py with argparse**
   - `train` command for single training runs
   - `optimize` command for CMA-ES 
   - `batch` command for multiple runs
   - `analyze` command for result analysis

2. **Add preset system**
   - Fast: 50 epochs, small model
   - Standard: 100 epochs, medium model  
   - Research: 500 epochs, large model
   - Grokking: optimized for grokking detection

3. **Asset file handling**
   - Accept comma-separated file paths
   - Validate file existence
   - Support glob patterns (*.csv)

### Phase 3: CMA-ES Refactoring
1. **Simplify cma_optimize.py**
   - Remove duplicated training code
   - Use `run_training()` function in objective
   - Focus on parameter space definition
   - Clean result aggregation

2. **Multi-objective support**
   - Support optimizing for correlation, sharpe, etc.
   - Configurable fitness function
   - Pareto front analysis

### Phase 4: Asset Configuration
1. **YAML configuration files**
   - Per-asset configuration in `assets/` directory
   - Override data files, preprocessing params
   - Reusable configurations

2. **Configuration inheritance**
   - Base configurations with overrides
   - Environment-specific configs (dev/prod)

### Phase 5: Testing & Validation
1. **Unit tests for core functions**
   - Test `run_training()` with mock data
   - Configuration validation tests
   - Result serialization tests

2. **Integration tests**
   - CLI command testing
   - CMA-ES orchestration testing
   - End-to-end workflow validation

## 🔧 Technical Specifications

### Core Training Function Signature
```python
def run_training(
    config: Dict[str, Any],           # Training configuration
    asset_files: List[str],           # CSV file paths  
    grokking: bool = False,           # Enable grokking detection
    output_dir: str = 'results',      # Output directory
    logger: Optional[Logger] = None   # Optional logger
) -> TrainingResult:
```

### CLI Command Structure
```bash
python cli.py train \
    --assets btc.csv,eth.csv \
    --epochs 100 \
    --grokking \
    --output-dir results/exp1 \
    --preset research
```

### Asset Configuration Format
```yaml
# assets/btc.yml
asset_name: "bitcoin"
data_file: "btc_training_fixed.csv"
preprocessing:
  window_size: 256
  horizon: 1000
  gamma: 0.99
training:
  batch_size: 128
  learning_rate: 0.001
```

### CMA-ES Integration
```python
def cma_objective(params):
    config = params_to_config(params)
    result = run_training(config, asset_files, grokking=True)
    return -result.metrics['combined_fitness']
```

## 🔍 Migration Strategy

### Backward Compatibility
- Keep current train.py as train_legacy.py
- Ensure existing scripts still work
- Gradual migration path

### File Movement Plan
```
train.py → 
├── train.py (core functions only)
├── cli.py (argument parsing)
└── src/training/
    ├── core.py (training implementation)
    ├── config.py (configuration)
    └── results.py (TrainingResult)
```

### Data Flow
```
CLI args → Config dict → run_training() → TrainingResult
CMA-ES → Config dict → run_training() → Fitness value
```

## ⚠️ Potential Challenges

1. **Logging system integration**
   - Need to handle logger passing cleanly
   - Console vs structured logging in different contexts

2. **Grokking mode vs parameter**
   - Ensure grokking works as boolean parameter
   - Maintain grokking metrics collection

3. **Asset file validation**
   - Handle missing files gracefully
   - Clear error messages for file format issues

4. **Configuration complexity**
   - Balance flexibility vs simplicity
   - Good defaults while allowing customization

## 🎯 Success Criteria

- [ ] Pure `run_training()` function with no CLI dependencies
- [ ] Clean CLI interface with presets and asset file support
- [ ] CMA-ES using train.py functions (no code duplication)
- [ ] Asset configuration system working
- [ ] All existing functionality preserved
- [ ] Comprehensive test coverage
- [ ] Documentation updated

This plan separates concerns cleanly while maintaining all existing functionality and improving testability.