"""Bounded repetition of a refused directory publish (Windows endpoint-protection locks)."""

from __future__ import annotations

from pathlib import Path

import pytest

from thesisim.io import publish


@pytest.fixture
def no_pause(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    pauses: list[float] = []
    monkeypatch.setattr(publish.time, "sleep", pauses.append)
    return pauses


def _refuse(monkeypatch: pytest.MonkeyPatch, times: int) -> list[int]:
    real = Path.rename
    calls = [0]

    def rename(self: Path, target: Path) -> Path:
        calls[0] += 1
        if calls[0] <= times:
            raise PermissionError(5, "Access is denied", str(self))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    return calls


def _work(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / ".incomplete-x"
    source.mkdir()
    (source / "data.txt").write_text("unchanged", encoding="utf-8")
    return source, tmp_path / "final"


def test_a_brief_refusal_is_repeated_and_the_files_are_published_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_pause: list[float]
) -> None:
    source, destination = _work(tmp_path)
    calls = _refuse(monkeypatch, 2)
    publish.publish_directory(source, destination)
    assert calls[0] == 3
    assert not source.exists()
    assert (destination / "data.txt").read_text(encoding="utf-8") == "unchanged"
    assert no_pause == [0.05, 0.1]


def test_a_persistent_refusal_is_raised_after_the_bounded_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_pause: list[float]
) -> None:
    source, destination = _work(tmp_path)
    calls = _refuse(monkeypatch, 10**6)
    with pytest.raises(PermissionError):
        publish.publish_directory(source, destination)
    assert calls[0] == publish.PUBLISH_ATTEMPTS
    assert len(no_pause) == publish.PUBLISH_ATTEMPTS - 1
    assert max(no_pause) <= publish.PUBLISH_MAX_PAUSE_SECONDS
    assert source.is_dir() and not destination.exists()


def test_a_destination_that_appears_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_pause: list[float]
) -> None:
    source, destination = _work(tmp_path)
    destination.mkdir()
    (destination / "other.txt").write_text("keep", encoding="utf-8")
    calls = _refuse(monkeypatch, 10**6)
    with pytest.raises(PermissionError):
        publish.publish_directory(source, destination)
    assert calls[0] == 1 and no_pause == []
    assert (destination / "other.txt").read_text(encoding="utf-8") == "keep"
    assert source.is_dir()


def test_other_errors_are_not_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_pause: list[float]
) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        publish.publish_directory(missing, tmp_path / "final")
    assert no_pause == []
