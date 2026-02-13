"""
Verification script for Subtask A implementation
Checks that all components are properly set up
"""

import sys
from pathlib import Path

def check_imports():
    """Check if all required packages can be imported."""
    print("Checking required packages...")
    
    required_packages = {
        'sentence_transformers': 'SentenceTransformer',
        'faiss': 'faiss',
        'dotenv': 'python-dotenv',
        'numpy': 'numpy',
        'torch': 'torch',
    }
    
    missing = []
    for module, package_name in required_packages.items():
        try:
            __import__(module)
            print(f"  [OK] {package_name}")
        except ImportError:
            print(f"  [MISSING] {package_name}")
            missing.append(package_name)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\nAll required packages are installed!")
    return True


def check_modules():
    """Check if all custom modules can be imported."""
    print("\nChecking custom modules...")
    
    sys.path.insert(0, str(Path(__file__).parent))
    
    modules = [
        'config',
        'data_loader',
        'embedding_generator',
        'index_builder',
        'retrieval_engine',
    ]
    
    for module_name in modules:
        try:
            __import__(module_name)
            print(f"  [OK] {module_name}.py")
        except Exception as e:
            print(f"  [ERROR] {module_name}.py: {e}")
            return False
    
    print("\nAll custom modules load successfully!")
    return True


def check_env():
    """Check if .env file exists and is properly configured."""
    print("\nChecking .env file...")
    
    project_root = Path(__file__).parent.parent
    env_file = project_root / '.env'
    
    if not env_file.exists():
        print(f"  [ERROR] .env file not found at {env_file}")
        return False
    
    print(f"  [OK] .env file exists at {env_file}")
    
    # Try to load config
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from config import Config
        config = Config()
        print(f"  [OK] Configuration loaded successfully")
        print(f"       Model: {config.embedding_model}")
        print(f"       Device: {config.device}")
        print(f"       Datasets: {', '.join(config.datasets)}")
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to load configuration: {e}")
        return False


def check_data_files():
    """Check if required data files exist."""
    print("\nChecking data files...")
    
    project_root = Path(__file__).parent.parent
    
    # Check corpus files
    corpus_path = project_root / 'corpora' / 'passage_level'
    if not corpus_path.exists():
        print(f"  [ERROR] Corpus directory not found: {corpus_path}")
        return False
    
    print(f"  [OK] Corpus directory exists")
    
    # Check retrieval tasks
    tasks_path = project_root / 'human' / 'retrieval_tasks'
    if not tasks_path.exists():
        print(f"  [ERROR] Retrieval tasks directory not found: {tasks_path}")
        return False
    
    print(f"  [OK] Retrieval tasks directory exists")
    
    # Check specific dataset files
    datasets = ['clapnq', 'cloud', 'fiqa', 'govt']
    for dataset in datasets:
        corpus_file = corpus_path / f"{dataset}.jsonl"
        if corpus_file.exists():
            print(f"  [OK] Corpus file: {dataset}.jsonl")
        else:
            print(f"  [WARNING] Corpus file not found: {dataset}.jsonl")
    
    return True


def check_directory_structure():
    """Check if directory structure is correct."""
    print("\nChecking directory structure...")
    
    required_files = [
        'config.py',
        'data_loader.py',
        'embedding_generator.py',
        'index_builder.py',
        'retrieval_engine.py',
        'main.py',
        'build_index.py',
        'README.md',
        'requirements.txt',
    ]
    
    base_path = Path(__file__).parent
    
    for file_name in required_files:
        file_path = base_path / file_name
        if file_path.exists():
            print(f"  [OK] {file_name}")
        else:
            print(f"  [MISSING] {file_name}")
            return False
    
    # Check test directory
    test_path = base_path / 'test'
    if test_path.exists() and test_path.is_dir():
        print(f"  [OK] test/ directory")
    else:
        print(f"  [MISSING] test/ directory")
        return False
    
    print("\nDirectory structure is correct!")
    return True


def main():
    """Run all verification checks."""
    print("="*70)
    print("Subtask A Implementation Verification")
    print("="*70)
    
    checks = [
        ("Package Installation", check_imports),
        ("Custom Modules", check_modules),
        ("Configuration", check_env),
        ("Directory Structure", check_directory_structure),
        ("Data Files", check_data_files),
    ]
    
    results = {}
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"\n[ERROR] {check_name} check failed: {e}")
            results[check_name] = False
    
    # Print summary
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    
    all_passed = True
    for check_name, result in results.items():
        status = "PASSED" if result else "FAILED"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {check_name}: {status}")
        if not result:
            all_passed = False
    
    print("="*70)
    
    if all_passed:
        print("\nAll checks passed! The implementation is ready to use.")
        print("\nNext steps:")
        print("  1. Run tests: python test/test_data_loader.py")
        print("  2. Build indexes: python build_index.py")
        print("  3. Run pipeline: python main.py")
    else:
        print("\nSome checks failed. Please fix the issues above.")
        print("Refer to README.md and QUICKSTART.md for setup instructions.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
