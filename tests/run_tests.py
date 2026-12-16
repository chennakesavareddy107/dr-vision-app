"""Standalone test runner without requiring pytest."""
import sys
import traceback
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import tests.test_inference as t

def run_all():
    tests = [
        ("test_01_checkpoint_and_config_exist", t.test_01_checkpoint_and_config_exist),
        ("test_02_model_loading_and_architecture", t.test_02_model_loading_and_architecture),
        ("test_03_api_health_endpoint", t.test_03_api_health_endpoint),
        ("test_04_api_model_info", t.test_04_api_model_info),
        ("test_05_inference_on_sample_images", t.test_05_inference_on_sample_images),
        ("test_06_invalid_image_handling", t.test_06_invalid_image_handling),
    ]

    passed = 0
    failed = 0

    print("=====================================================================")
    print("                 DR VISION - AUTOMATED TEST SUITE                    ")
    print("=====================================================================")

    for name, func in tests:
        print(f"\n[RUNNING] {name}...")
        try:
            func()
            print(f"[PASSED]  {name}")
            passed += 1
        except Exception as e:
            print(f"[FAILED]  {name}")
            traceback.print_exc()
            failed += 1

    print("\n=====================================================================")
    print(f"Results: {passed} PASSED, {failed} FAILED (Total: {len(tests)})")
    print("=====================================================================")

    if failed > 0:
        sys.exit(1)

if __name__ == "__main__":
    run_all()
