from pathlib import Path
import shutil

import pytest

from dsa_bench.install_kvaf import FILES, MANIFEST, install_kvaf


@pytest.fixture
def source(tmp_path):
    target = tmp_path / "runtime/src"
    target.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures/kvaf_trace"
    for path in fixture.iterdir():
        shutil.copyfile(path, target / path.name)
    return tmp_path


def snapshot(root):
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_install_check_repeat_restore(source):
    original = snapshot(source)
    assert "check passed" in install_kvaf(source, check=True)
    assert snapshot(source) == original
    install_kvaf(source)
    installed = snapshot(source)
    assert "region_id=%llu" in (source / FILES[1]).read_text()
    assert "CpuPullTraceScope trace" in (source / FILES[2]).read_text()
    assert "already installed" in install_kvaf(source)
    assert snapshot(source) == installed
    install_kvaf(source, restore=True, check=True)
    assert snapshot(source) == installed
    install_kvaf(source, restore=True)
    assert snapshot(source) == original
    install_kvaf(source)  # Reinstallation after restore works.


def test_conflict_changes_nothing(source):
    (source / FILES[2]).write_text("incompatible implementation\n")
    before = snapshot(source)
    with pytest.raises(ValueError, match="incompatible"):
        install_kvaf(source)
    assert snapshot(source) == before


def test_restore_preserves_user_edits(source):
    install_kvaf(source)
    path = source / FILES[1]
    path.write_text(path.read_text() + "// user edit\n")
    before = snapshot(source)
    with pytest.raises(ValueError, match="changed after"):
        install_kvaf(source, restore=True)
    assert snapshot(source) == before


def test_unrelated_edit_preserved(source):
    path = source / FILES[1]
    path.write_text(
        path.read_text().replace(
            "#include <cstdio>", "#include <cstdio>\n// local customization", 1
        )
    )
    original = snapshot(source)
    install_kvaf(source)
    install_kvaf(source, restore=True)
    assert snapshot(source) == original


def test_backup_corruption(source):
    install_kvaf(source)
    path = source / MANIFEST
    path.write_text(path.read_text().replace('"before": "', '"before": "bad', 1))
    with pytest.raises(ValueError, match="checksum"):
        install_kvaf(source, restore=True)


def test_cli(source, capsys):
    from dsa_bench.cli import main

    assert main(["install", "--kvaf-root", str(source), "--check"]) == 0
    assert "no files written" in capsys.readouterr().out


def test_persistent_worker_snapshots_identity_for_each_read(source):
    fixture = Path(__file__).parent / "fixtures/kvaf_main/worker_excerpt.cc"
    worker = source / FILES[2]
    shutil.copyfile(fixture, worker)
    original = snapshot(source)
    install_kvaf(source)
    code = worker.read_text()
    assert code.index("for (;;)") < code.index("CpuPullTraceScope trace")
    assert (
        code.index("CpuPullTraceScope trace")
        < code.index("lock.unlock()")
        < code.index("backend->Read")
    )
    install_kvaf(source, restore=True)
    assert snapshot(source) == original
