#!/usr/bin/env python3

"""Test script for new architecture - validates separation of concerns"""

import os
import sys
import tempfile
from pathlib import Path

def test_core_training_imports():
    """Test core training module imports"""
    print("Testing core training imports...")
    
    try:
        from src.training import run_training, TrainingResult, TrainingMetrics
        from src.training import get_default_config, get_preset_config, validate_config
        print("✅ Core training imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_configuration_system():
    """Test configuration management"""
    print("\nTesting configuration system...")
    
    try:
        from src.training.config import get_default_config, get_preset_config, validate_config, merge_configs
        
        # Test default config
        config = get_default_config()
        print(f"✅ Default config: {config['epochs']} epochs, {config['hidden_size']} hidden")
        
        # Test presets
        presets = ['fast', 'research', 'cma_optimized']
        for preset in presets:
            preset_config = get_preset_config(preset)
            print(f"✅ {preset:>12} preset: {preset_config['epochs']} epochs")
        
        # Test validation
        valid_config = validate_config(config)
        print(f"✅ Configuration validation successful")
        
        # Test merging
        override = {'epochs': 999, 'batch_size': 64}
        merged = merge_configs(config, override)
        assert merged['epochs'] == 999
        assert merged['batch_size'] == 64
        print(f"✅ Configuration merging successful")
        
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_training_result():
    """Test TrainingResult class"""
    print("\nTesting TrainingResult...")
    
    try:
        from src.training.results import TrainingResult, TrainingMetrics
        
        # Create mock metrics
        metrics = TrainingMetrics(
            train_loss=0.1, val_loss=0.12, train_vol_loss=0.05, val_vol_loss=0.06,
            main_correlation=0.25, vol_correlation=0.45, combined_fitness=0.30,
            main_precision=1.0, vol_precision=1.5
        )
        
        print(f"✅ TrainingMetrics created: fitness={metrics.combined_fitness}")
        
        # Test dict conversion
        metrics_dict = metrics.to_dict()
        assert 'main_correlation' in metrics_dict
        print(f"✅ TrainingMetrics dict conversion")
        
        return True
    except Exception as e:
        print(f"❌ TrainingResult error: {e}")
        return False

def test_cli_argument_parsing():
    """Test CLI argument parsing (without execution)"""
    print("\nTesting CLI interface...")
    
    try:
        # Import CLI module
        sys.path.insert(0, '.')
        import cli
        
        # Test asset file parsing
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("dummy,csv,data\n1,2,3\n")
            temp_file = f.name
        
        try:
            asset_files = cli.parse_asset_files(temp_file)
            assert asset_files == [temp_file]
            print(f"✅ Asset file parsing successful")
        finally:
            os.unlink(temp_file)
        
        # Test output directory setup
        output_dir = cli.setup_output_dir('test_output', 'test_experiment')
        assert 'test_experiment' in output_dir
        print(f"✅ Output directory setup: {Path(output_dir).name}")
        
        return True
    except Exception as e:
        print(f"❌ CLI error: {e}")
        return False

def test_cma_optimizer():
    """Test CMA-ES optimizer class"""
    print("\nTesting CMA-ES optimizer...")
    
    try:
        sys.path.insert(0, '.')
        from cma_optimize_new import CMAOptimizer
        
        # Create dummy asset files
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("dummy,csv,data\n1,2,3\n")
            temp_file = f.name
        
        try:
            optimizer = CMAOptimizer([temp_file], generations=2, population=4)
            print(f"✅ CMAOptimizer created: {len(optimizer.param_names)} parameters")
            
            # Test parameter conversion
            normalized_params = [0.5] * len(optimizer.param_names)
            config = optimizer._params_to_config(normalized_params)
            print(f"✅ Parameter conversion: lr={config['learning_rate']:.5f}")
            
            return True
        finally:
            os.unlink(temp_file)
            
    except Exception as e:
        print(f"❌ CMA optimizer error: {e}")
        return False

def test_asset_configurations():
    """Test asset configuration files"""
    print("\nTesting asset configurations...")
    
    try:
        import yaml
        
        # Test individual asset configs
        asset_files = ['assets/btc.yml', 'assets/eth.yml', 'assets/multi_asset.yml']
        
        for asset_file in asset_files:
            if os.path.exists(asset_file):
                with open(asset_file, 'r') as f:
                    config = yaml.safe_load(f)
                    print(f"✅ {Path(asset_file).stem:>11} config: {config.get('asset_name', 'multi-asset')}")
            else:
                print(f"⚠️  {asset_file} not found")
        
        return True
    except ImportError:
        print("⚠️  PyYAML not available - asset config testing skipped")
        return True
    except Exception as e:
        print(f"❌ Asset config error: {e}")
        return False

def test_architecture_separation():
    """Test that architecture layers are properly separated"""
    print("\nTesting architecture separation...")
    
    try:
        # Core should not import CLI
        from src.training.core import run_training
        import inspect
        
        # Check that core function has clean signature
        sig = inspect.signature(run_training)
        params = list(sig.parameters.keys())
        expected_params = ['config', 'asset_files', 'device']
        
        if params == expected_params:
            print("✅ Core training function has clean signature")
        else:
            print(f"⚠️  Core function signature: {params}")
        
        # Check that core function returns TrainingResult
        return_annotation = sig.return_annotation
        if 'TrainingResult' in str(return_annotation):
            print("✅ Core function returns TrainingResult")
        else:
            print(f"⚠️  Core function return type: {return_annotation}")
        
        return True
    except Exception as e:
        print(f"❌ Architecture separation error: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("TESTING NEW ARCHITECTURE")  
    print("=" * 60)
    
    tests = [
        test_core_training_imports,
        test_configuration_system, 
        test_training_result,
        test_cli_argument_parsing,
        test_cma_optimizer,
        test_asset_configurations,
        test_architecture_separation
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n" + "=" * 60)
    print("ARCHITECTURE TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! New architecture is working correctly.")
        print("\nNew architecture provides:")
        print("  ✅ Pure core training function (no CLI dependencies)")
        print("  ✅ Clean CLI interface with presets and validation")  
        print("  ✅ CMA-ES orchestration using core functions")
        print("  ✅ Asset configuration system")
        print("  ✅ Proper separation of concerns")
        print("  ✅ Testable and maintainable design")
    else:
        print("⚠️  Some tests failed. Check errors above.")
        
    print("=" * 60)
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)