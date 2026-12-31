import pytest

from src.lab.history import recent, restore, save


def test_revisions(tmp_path):
    db = tmp_path / "research.db"
    x = save(db, "idea", {"settings": {"cost": 2}})
    y = save(db, "idea", {"settings": {"cost": 3}})
    assert y["version"] == 2 and x["fingerprint"] != y["fingerprint"]
    assert save(db, "another", {})["version"] == 1
    assert restore(db, x["id"])["settings"]["cost"] == 2
    assert recent(db)[1] == y
    with pytest.raises(ValueError):
        restore(db, 900)
