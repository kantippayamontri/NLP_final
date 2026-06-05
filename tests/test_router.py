from temolog.router import route_query


def test_short_action_question_routes_to_symbolic():
    assert route_query("when did he sit?") == "symbolic"
    assert route_query("when did he stand?") == "symbolic"


def test_descriptive_question_routes_to_rag():
    assert route_query("when was he sitting in front of the computer?") == "rag"
    assert route_query("when was he standing near the table?") == "rag"


def test_non_action_words_do_not_trigger_symbolic_route():
    assert route_query("what is in the drawer?") == "rag"
    assert route_query("where is the bread?") == "rag"
