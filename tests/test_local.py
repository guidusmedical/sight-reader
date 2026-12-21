from sight_reader.local import MAX_QUOTE_TOKENS, Form

QUOTE = 99


def form():
    return Form([("quote", "body_part"), ("fixed", [1, 2]),
                 ("pick", "body_part", [[10, 11, 5], [10, 12, 5], [20, 5]])], QUOTE)


def test_a_form_is_filled_in_order():
    f = form()
    assert f.allowed() is None          # quoting: any plain text
    for t in (7, 8, QUOTE):
        f.write(t)
    assert f.allowed() == [1]           # fixed words leave no choice
    f.write(1)
    f.write(2)
    assert f.allowed() == [10, 20]      # picking: only words that start a listed code
    f.write(10)
    assert f.allowed() == [11, 12]
    f.write(12)
    f.write(5)
    assert f.done and f.answers == {"body_part_quote": [7, 8, QUOTE], "body_part_pick": [10, 12, 5]}


def test_endless_quotes_are_cut_off():
    f = form()
    for _ in range(MAX_QUOTE_TOKENS):
        assert f.allowed() is None
        f.write(7)
    assert f.allowed() == [QUOTE]


def test_a_short_code_does_not_hide_a_longer_one():
    """'Burns' must not be picked early when 'Burns, scald' is also listed."""
    f = Form([("pick", "diagnosis", [[3, 5], [3, 4, 6, 5]])], QUOTE)
    f.write(3)
    assert f.allowed() == [4, 5] and not f.done
