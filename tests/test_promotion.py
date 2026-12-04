from src.register import should_promote


def test_first_model_is_always_promoted():
    assert should_promote(0.50, None)


def test_better_model_is_promoted():
    assert should_promote(0.62, 0.60)


def test_worse_model_is_rejected():
    assert not should_promote(0.58, 0.60)


def test_gain_below_required_margin_is_rejected():
    assert not should_promote(0.601, 0.60, min_improvement=0.01)