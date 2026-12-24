from unittest.mock import Mock

import pytest

from openwakeword.negative_phrases import build_negative_phrases


def test_overlapping_targets_and_independent_splits():
    targets = ["verona", "hey verona"]
    custom = ["veronas", "VERONA hey"]
    generate = Mock(side_effect=[["train"], ["verona", "hey verona"], ["test"], ["hey  VERONA now"]])

    assert build_negative_phrases(targets, custom, 20, generate) == ["veronas", "train"]
    assert build_negative_phrases(targets, custom, 10, generate) == ["veronas", "test"]
    assert custom == ["veronas", "VERONA hey"]
    assert [call.kwargs["N"] for call in generate.call_args_list] == [10, 10, 5, 5]


def test_multiword_target_requires_adjacent_words():
    generate = Mock(return_value=["say hey joe now", "hey there joe", "joe"])
    assert build_negative_phrases(["hey joe"], [], 3, generate) == ["hey there joe", "joe"]


def test_no_valid_negatives():
    with pytest.raises(ValueError, match="custom_negative_phrases"):
        build_negative_phrases(["verona"], [], 1, Mock(return_value=["verona"]))
