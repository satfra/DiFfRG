import json
import threading
import time

from DiFfRG.toolchain.cache import BuildLock, clear_builds


def test_clear_builds_keeps_a_build_finishing_under_the_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("DIFFRG_CACHE_DIR", str(tmp_path))
    folder = tmp_path / "abc"
    old = tmp_path / "old"
    old.mkdir()
    (old / "metadata.json").write_text(json.dumps({"built_at": 0}))

    deleted = []
    with BuildLock(folder):  # a build in progress: no metadata yet
        cleaner = threading.Thread(target=lambda: deleted.extend(clear_builds(older_than_days=1)))
        cleaner.start()
        time.sleep(0.2)  # let the cleaner wait for the lock
        (folder / "metadata.json").write_text(json.dumps({"built_at": time.time()}))
    cleaner.join()

    assert deleted == [old]
    assert (folder / "metadata.json").is_file()
