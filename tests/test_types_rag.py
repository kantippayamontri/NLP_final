from temolog.types import QueryResult


def test_query_result_carries_route_and_evidence():
    result = QueryResult(
        route="symbolic",
        answer="12.0-15.0",
        explanation="Matched sit event",
        confidence=1.0,
        evidence=["frame 120: a man sitting in a chair"],
    )
    assert result.route == "symbolic"
    assert result.confidence == 1.0
