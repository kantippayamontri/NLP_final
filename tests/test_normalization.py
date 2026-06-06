import pytest

from temolog.normalization import normalize_action_text


def test_normalize_action_text_prefers_manual_aliases():
    result = normalize_action_text("jogging")

    assert result["predicate"] == "walk"
    assert result["source"] == "manual"


def test_normalize_action_text_uses_embedding_fallback(monkeypatch):
    monkeypatch.setattr(
        "temolog.normalization._nearest_canonical_predicate",
        lambda text, threshold=0.55: ("hold", 0.81),
    )

    result = normalize_action_text("gripping")

    assert result["predicate"] == "hold"
    assert result["source"] == "embedding"


import temolog.normalization as normalization


class _FakeRow:
    def __init__(self, values):
        self._values = values

    def __getitem__(self, index):
        return self._values[index]


def test_normalize_action_text_encodes_canonical_labels_once(monkeypatch):
    calls = []

    class FakeModel:
        def encode(self, value, convert_to_tensor=True):
            calls.append(value)
            if isinstance(value, list):
                return [f"label-{i}" for i, _ in enumerate(value)]
            return f"text:{value}"

    def fake_cos_sim(text_vector, label_vectors):
        return [_FakeRow([0.81] + [0.05] * (len(label_vectors) - 1))]

    monkeypatch.setattr(normalization, "_MODEL", FakeModel())
    monkeypatch.setattr(normalization, "_CANONICAL_LABEL_VECTORS", None)
    monkeypatch.setattr(normalization, "cos_sim", fake_cos_sim)

    normalization.normalize_action_text("gripping")
    normalization.normalize_action_text("clutching")

    label_calls = [value for value in calls if isinstance(value, list)]
    assert len(label_calls) == 1


def test_normalize_action_text_preserves_manual_alias_fast_path(monkeypatch):
    class ExplodingModel:
        def encode(self, value, convert_to_tensor=True):
            raise AssertionError("manual aliases should not call encode")

    monkeypatch.setattr(normalization, "_MODEL", ExplodingModel())

    result = normalization.normalize_action_text("jogging")

    assert result == {"predicate": "walk", "source": "manual", "score": 1.0}


def test_normalize_action_text_exact_canonical_name_bypasses_model(monkeypatch):
    class ExplodingModel:
        def encode(self, value, convert_to_tensor=True):
            raise AssertionError("exact canonical names should not call encode")

    monkeypatch.setattr(normalization, "_MODEL", ExplodingModel())

    result = normalization.normalize_action_text("walk")

    assert result == {"predicate": "walk", "source": "manual", "score": 1.0}


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("drinking", "drink"),
        ("writing", "write"),
        ("reading", "read"),
        ("washing", "wash"),
        ("cleaning", "clean"),
        ("playing", "play"),
        ("drawing", "draw"),
    ],
)
def test_normalize_action_text_supports_new_canonical_verbs(surface, expected):
    result = normalize_action_text(surface)
    assert result["predicate"] == expected
    assert result["source"] == "manual"


from temolog.normalization import normalize_object_text


def test_normalize_object_text_aliases_demo_objects():
    assert normalize_object_text("mug") == "cup"
    assert normalize_object_text("coffee cup") == "cup"
    assert normalize_object_text("remote control") == "remote"
    assert normalize_object_text("vacuum cleaner") == "vacuum"
    assert normalize_object_text("refrigerator") == "fridge"
    assert normalize_object_text("sofa") == "couch"
    assert normalize_object_text("backpack") == "bag"
    assert normalize_object_text("cellphone") == "phone"
    assert normalize_object_text("cell phone") == "phone"


def test_normalize_object_text_preserves_unknown_objects():
    assert normalize_object_text("door") == "door"
    assert normalize_object_text("sink") == "sink"
    assert normalize_object_text("window") == "window"


def test_normalize_object_text_handles_empty_values():
    assert normalize_object_text(None) is None
    assert normalize_object_text("") is None


from temolog.normalization import normalize_object_phrase


def test_normalize_object_phrase_strips_adjectives_to_canonical_head():
    assert normalize_object_phrase("small orange cup") == "cup"


def test_normalize_object_phrase_preserves_compound_aliases():
    assert normalize_object_phrase("black remote control") == "remote"
    assert normalize_object_phrase("blue water bottle") == "bottle"
    assert normalize_object_phrase("vacuum cleaner") == "vacuum"
    assert normalize_object_phrase("coffee cup") == "cup"


def test_normalize_object_phrase_preserves_unknown_phrase():
    assert normalize_object_phrase("wooden kitchen thing") == "wooden kitchen thing"


def test_normalize_object_phrase_handles_empty_values():
    assert normalize_object_phrase(None) is None
    assert normalize_object_phrase("") is None
