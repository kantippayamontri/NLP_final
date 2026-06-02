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