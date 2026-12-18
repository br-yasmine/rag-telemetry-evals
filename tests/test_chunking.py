"""Fixed-size token chunking: windows, overlap and exact text preservation."""

import pytest

from ragdocs.ingest import split_by_offsets, token_windows


def test_windows_cover_every_token_with_the_requested_overlap():
    windows = token_windows(n_tokens=1000, size=256, overlap=32)
    assert windows[0] == (0, 256)
    assert windows[-1][1] == 1000
    for (s1, e1), (s2, _) in zip(windows, windows[1:]):
        assert e1 - s2 == 32, "consecutive windows must share exactly `overlap` tokens"
        assert s2 > s1, "windows must move forward"
    covered = set()
    for start, end in windows:
        covered.update(range(start, end))
    assert covered == set(range(1000))


def test_no_window_is_longer_than_size_or_empty():
    for n in (1, 5, 255, 256, 257, 480, 1000):
        for start, end in token_windows(n, size=256, overlap=32):
            assert 0 < end - start <= 256


def test_short_text_gives_one_window_and_empty_text_none():
    assert token_windows(10, size=256, overlap=32) == [(0, 10)]
    assert token_windows(256, size=256, overlap=32) == [(0, 256)]
    assert token_windows(0, size=256, overlap=32) == []


def test_text_exactly_one_step_longer_does_not_create_a_tiny_duplicate_tail():
    # 256 + 224 tokens: the second window ends exactly at the end.
    assert token_windows(480, size=256, overlap=32) == [(0, 256), (224, 480)]


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_invalid_parameters_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        token_windows(100, size=size, overlap=overlap)


def _word_offsets(text):
    """Stand-in for a tokenizer: one 'token' per whitespace-separated word."""
    offsets, position = [], 0
    for word in text.split():
        start = text.index(word, position)
        offsets.append((start, start + len(word)))
        position = start + len(word)
    return offsets


def test_split_by_offsets_keeps_original_characters_and_code():
    text = "Use df.fillna(0) to replace NaN.\nThen call df.dropna(how='all') if needed."
    pieces = split_by_offsets(text, _word_offsets(text), size=4, overlap=1)
    assert pieces[0] == ("Use df.fillna(0) to replace", 4)
    # Code survives untouched, and the overlap word appears in both chunks.
    assert any("df.dropna(how='all')" in piece for piece, _ in pieces)
    assert pieces[1][0].startswith("replace")
    # Every word of the source appears in some chunk.
    joined = " ".join(piece for piece, _ in pieces)
    assert all(word in joined for word in text.split())
