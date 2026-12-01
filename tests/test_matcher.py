"""Testy dopasowania embeddingu do wzorców w bazie."""
import numpy as np

from jetson_reid.reid.database import PatternsDatabase
from jetson_reid.reid.matcher import ObjectMatcher


def make_matcher(config_file, patterns):
    db = PatternsDatabase(config_file)
    for name, class_name, embedding in patterns:
        db.add_pattern(name, class_name, np.asarray(embedding, dtype=np.float32))
    return ObjectMatcher(db, config_file)


def test_matches_most_similar_pattern(config_file):
    matcher = make_matcher(config_file, [
        ("person_a", "person", [1, 0, 0]),
        ("person_b", "person", [0, 1, 0]),
    ])

    name, similarity = matcher.match(np.array([0.05, 1.0, 0.0]), "person")

    assert name == "person_b"
    assert similarity > 0.99


def test_below_threshold_is_unknown(config_file):
    matcher = make_matcher(config_file, [("person_a", "person", [1, 0, 0])])

    # podobieństwo ~0.71 < próg 0.9 dla klasy person
    name, _ = matcher.match(np.array([1.0, 1.0, 0.0]), "person")

    assert name is None


def test_no_patterns_for_class(config_file):
    matcher = make_matcher(config_file, [("person_a", "person", [1, 0, 0])])

    assert matcher.match(np.array([1.0, 0.0, 0.0]), "bus") == (None, 0.0)


def test_embedding_size_mismatch_is_skipped(config_file):
    # np. wzorzec z EfficientNet (1280) vs embedding z OSNet (512)
    matcher = make_matcher(config_file, [("person_a", "person", np.ones(1280))])

    name, _ = matcher.match(np.ones(512), "person")

    assert name is None
