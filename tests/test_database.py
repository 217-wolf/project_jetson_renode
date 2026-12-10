"""Testy bazy znanych wzorców (zapis na dysk i ponowny odczyt)."""
import numpy as np

from jetson_reid.reid.database import PatternsDatabase


def test_pattern_survives_reload(config_file):
    db = PatternsDatabase(config_file)
    embedding = np.arange(8, dtype=np.float32)
    db.add_pattern("person_001", "person", embedding, confidence=0.7)

    reloaded = PatternsDatabase(config_file)

    patterns = reloaded.get_patterns_klasa("person")
    assert [p["name"] for p in patterns] == ["person_001"]
    np.testing.assert_array_equal(patterns[0]["embedding"], embedding)
    assert patterns[0]["confidence"] == 0.7


def test_adding_same_name_replaces_pattern(config_file):
    db = PatternsDatabase(config_file)
    db.add_pattern("bus_001", "bus", np.zeros(4))
    db.add_pattern("bus_001", "bus", np.ones(4))

    reloaded = PatternsDatabase(config_file)

    patterns = reloaded.get_patterns_klasa("bus")
    assert len(patterns) == 1
    np.testing.assert_array_equal(patterns[0]["embedding"], np.ones(4))


def test_remove_pattern(config_file):
    db = PatternsDatabase(config_file)
    db.add_pattern("person_001", "person", np.ones(4))

    assert db.remove_pattern("person_001", "person")
    assert PatternsDatabase(config_file).get_statistics()["total_patterns"] == 0


def test_clear_keeps_reid_directory(config_file):
    db = PatternsDatabase(config_file)
    reid_file = db.db_path / "reid" / "keep.txt"
    reid_file.parent.mkdir(parents=True)
    reid_file.write_text("x")
    db.add_pattern("person_001", "person", np.ones(4))

    db.clear()

    assert db.get_statistics()["total_patterns"] == 0
    assert reid_file.exists()
