def pytest_configure(config):
    config.addinivalue_line("markers", "smoke: end-to-end runner runs on the dev sample (slow)")
