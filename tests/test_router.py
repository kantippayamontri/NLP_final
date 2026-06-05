from temolog.query import analyze_query
from temolog.router import decide_route, route_query


def test_short_action_question_routes_to_symbolic():
    assert route_query("when did he sit?") == "symbolic"
    assert route_query("when did he stand?") == "symbolic"


def test_descriptive_question_routes_to_rag():
    assert route_query("when was he sitting in front of the computer?") == "rag"
    assert route_query("when was he standing near the table?") == "rag"


def test_non_action_words_do_not_trigger_symbolic_route():
    assert route_query("what is in the drawer?") == "rag"
    assert route_query("where is the bread?") == "rag"


def test_decide_route_prefers_structured_when_fallback_used():
    pattern, meta = analyze_query("person gives bag then leaves room")
    decision = decide_route("person gives bag then leaves room", pattern, meta)

    assert decision.primary_route == "structured"
    assert decision.allow_symbolic_exact is False
    assert 0.35 <= decision.score < 0.60


def test_decide_route_prefers_structured_for_partial_symbolic_query():
    pattern, meta = analyze_query("person carry something near door")
    decision = decide_route("person carry something near door", pattern, meta)

    assert decision.primary_route == "structured"
    assert 0.35 <= decision.score < 0.60


def test_decide_route_structured_disables_symbolic_exact():
    pattern, meta = analyze_query("person carry bag near door")
    decision = decide_route("person carry bag near door", pattern, meta)

    assert decision.primary_route == "structured"
    assert decision.allow_symbolic_exact is False
    assert 0.35 <= decision.score < 0.60


def test_decide_route_prefers_rag_for_open_ended_query():
    pattern, meta = analyze_query("where is bread near sink")
    decision = decide_route("where is bread near sink", pattern, meta)

    assert decision.primary_route == "rag"
    assert decision.allow_symbolic_exact is False
    assert decision.score < 0.45
