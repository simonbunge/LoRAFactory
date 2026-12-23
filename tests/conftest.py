import os

collect_ignore = [
    "test_cross_integration.py",
    "test_torch_gpt2.py",
    "test_conversion.py",
    "test_int8.py",
    "test_validation.py",
    "test_verify_peft.py",
]


def pytest_addoption(parser):
    parser.addoption(
        "--with-ml",
        action="store_true",
        help="Run offline CPU model tests (requires the ml extra)",
    )


def pytest_configure(config):
    if config.getoption("--with-ml") or os.environ.get("LF_TEST_ML") == "1":
        os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
        collect_ignore.clear()
