from temolog.events import merge_predicates_to_events
from temolog.logic import extract_predicates
from temolog.matcher import match_pattern
from temolog.query import parse_query


def test_demo_caption_cup_in_hand_matches_hold_cup_query():
    caption = (
        "The image shows a young boy sitting at a wooden table "
        "with a cup of coffee in his hand."
    )
    predicates = extract_predicates(
        caption, frame_index=140, time_sec=28.6, method="srl"
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, meta = parse_query("when hold cup")
    assert meta["used_fallback"] is True
    assert pattern.steps[0]["predicate"] == "hold"
    assert pattern.steps[0]["args"]["object"] == "cup"

    matches = match_pattern("0A8CF", events, pattern)
    assert matches
    assert matches[0].start_time == 28.6
    assert any(ev.type == "hold" for ev in matches[0].matched_events)


def test_demo_caption_cup_in_hand_matches_hold_mug_query():
    caption = (
        "A woman has a mug in her hand."
    )
    predicates = extract_predicates(
        caption, frame_index=0, time_sec=1.0, method="dep"
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, meta = parse_query("hold mug")
    matches = match_pattern("test", events, pattern)

    assert matches
    assert any(ev.type == "hold" and ev.args.get("object") == "cup"
               for ev in matches[0].matched_events)


def test_demo_remote_control_in_hand_matches_remote_query():
    caption = "A man has a remote control in his hand."
    predicates = extract_predicates(
        caption, frame_index=10, time_sec=2.0, method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold remote control")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].type == "hold"
    assert matches[0].matched_events[0].args["object"] == "remote"


def test_demo_water_bottle_in_hand_matches_bottle_query():
    caption = "A woman has a water bottle in her hand."
    predicates = extract_predicates(
        caption, frame_index=12, time_sec=3.0, method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold bottle")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].type == "hold"
    assert matches[0].matched_events[0].args["object"] == "bottle"


def test_demo_small_orange_cup_in_hand_matches_hold_cup():
    caption = "A boy has a small orange cup in his hand."
    predicates = extract_predicates(
        caption, frame_index=10, time_sec=28.6, method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold cup")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].type == "hold"
    assert matches[0].matched_events[0].args["object"] == "cup"


def test_demo_black_remote_control_in_hand_matches_remote():
    caption = "A man has a black remote control in his hand."
    predicates = extract_predicates(
        caption, frame_index=11, time_sec=31.0, method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold remote control")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].args["object"] == "remote"


def test_demo_small_orange_cup_verbose_query_still_matches():
    """Query with adjectives should still match normalized event."""
    caption = "A boy has a small orange cup in his hand."
    predicates = extract_predicates(
        caption, frame_index=10, time_sec=28.6, method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold small orange cup")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].args["object"] == "cup"


def test_demo_explicit_small_orange_cup_matches_hold_cup_query():
    caption = "A man holds a small orange cup."

    predicates = extract_predicates(
        caption,
        frame_index=20,
        time_sec=5.0,
        method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold cup")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].args["object"] == "cup"


def test_demo_explicit_black_remote_control_matches_hold_remote_query():
    caption = "A man holds a black remote control."

    predicates = extract_predicates(
        caption,
        frame_index=21,
        time_sec=6.0,
        method="dep",
    )
    events = merge_predicates_to_events(predicates, gap_threshold=0.2)

    pattern, _ = parse_query("when hold remote control")
    matches = match_pattern("demo", events, pattern)

    assert matches
    assert matches[0].matched_events[0].args["object"] == "remote"
