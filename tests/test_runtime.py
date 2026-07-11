import src.training.core as core


def test_physical_core_detection_is_cached(monkeypatch):
    calls = 0

    class Result:
        returncode = 0
        stdout = "12\n"

    def fake_run(*args, **kwargs):
        nonlocal calls
        calls += 1
        return Result()

    core._detect_physical_cores.cache_clear()
    monkeypatch.setattr(core.subprocess, "run", fake_run)
    try:
        assert core._detect_physical_cores() == 12
        assert core._detect_physical_cores() == 12
        assert calls == 1
    finally:
        core._detect_physical_cores.cache_clear()
