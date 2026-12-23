import os

collect_ignore = (
    []
    if os.environ.get("LF_TEST_ML") == "1"
    else [
        "test_cross_integration.py",
        "test_torch_gpt2.py",
        "test_conversion.py",
        "test_int8.py",
        "test_validation.py",
        "test_verify_peft.py",
    ]
)
