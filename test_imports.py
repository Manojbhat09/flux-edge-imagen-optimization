#!/usr/bin/env python3
"""
Test script to verify all imports work correctly in the organized structure.
"""

def test_imports():
    """Test all major imports to ensure the package structure works."""
    print("🧪 Testing FLUX Edge Optimization Framework imports...")
    
    try:
        # Test core package import
        from flux_edge_optimization import IterativePruner, LPIPSEvaluator, AttentionHook, ModelUtils
        print("✅ Core package imports successful")
        
        # Test pruning imports
        from flux_edge_optimization.src.pruning import IterativePruner, LPIPSPruner
        print("✅ Pruning module imports successful")
        
        # Test evaluation imports
        from flux_edge_optimization.src.evaluation import QualityMetrics, TAESDAnalyzer
        print("✅ Evaluation module imports successful")
        
        # Test hooks imports
        from flux_edge_optimization.src.hooks import AttentionHook, FeedForwardHook, NormHook
        print("✅ Hooks module imports successful")
        
        # Test utils imports
        from flux_edge_optimization.src.utils import ModelUtils
        print("✅ Utils module imports successful")
        
        print("\n🎉 All imports successful! Package structure is working correctly.")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = test_imports()
    exit(0 if success else 1)
