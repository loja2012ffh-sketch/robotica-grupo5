"""Tests of the declared rule set (run: python3 -m pytest src/lite6_challenge/test)."""
from lite6_challenge.rules import Game


def moves(g):
    return [str(m) for m in g.legal_moves()]


def test_opening():
    g = Game()
    assert len(g.board) == 24 and g.turn == 'w'
    assert moves(g) == ['a3-b4', 'c3-b4', 'c3-d4', 'e3-d4', 'e3-f4', 'g3-f4', 'g3-h4']


def test_capture_is_compulsory():
    g = Game({'c3': 'w', 'd4': 'b', 'a1': 'w'}, 'w')
    assert moves(g) == ['c3xe5']
    try:
        g.parse_move('a1-b2')
        assert False
    except ValueError as e:
        assert 'compulsory' in str(e)


def test_man_captures_backwards():
    g = Game({'e5': 'w', 'd4': 'b'}, 'w')
    assert moves(g) == ['e5xc3']


def test_chain_and_majority():
    # c3 takes d4 then f6 (2); a1 takes b2 only (1): majority -> only the chain
    g = Game({'c3': 'w', 'd4': 'b', 'f6': 'b', 'a3': 'w', 'b4': 'b', 'c5': 'b'}, 'w')
    assert moves(g) == ['c3xe5xg7']
    g.apply(g.parse_move('c3xe5xg7'))
    assert set(g.board) == {'g7', 'a3', 'b4', 'c5'} and g.turn == 'b'


def test_same_piece_not_jumped_twice_and_captured_block():
    # four men around e3: the ring c3-e5-g3-e1-c3 takes each once and lands back on the vacated c3
    g = Game({'c3': 'w', 'd4': 'b', 'f4': 'b', 'f2': 'b', 'd2': 'b'}, 'w')
    for m in g.legal_moves():
        assert len(set(m.captured)) == len(m.captured)
    assert [str(m) for m in g.legal_moves()] == ['c3xe1xg3xe5xc3', 'c3xe5xg3xe1xc3']


def test_promotion_only_at_end_of_move():
    g = Game({'c7': 'w', 'h1': 'b'}, 'w')
    m = g.parse_move('c7-d8')
    assert g.promotes(m)
    g.apply(m)
    assert g.board['d8'] == 'W'


def test_single_square_dama():
    g = Game({'d4': 'W', 'h8': 'b'}, 'w')
    assert moves(g) == ['d4-c3', 'd4-c5', 'd4-e3', 'd4-e5']


def test_illegal_refused():
    g = Game()
    for bad, why in (('c3-c4', 'illegal'), ('d4-e5', 'no piece'), ('b6-a5', 'white to move')):
        try:
            g.parse_move(bad)
            assert False, bad
        except ValueError as e:
            assert why in str(e), (bad, str(e))


def test_winner():
    g = Game({'a1': 'w', 'b2': 'b', 'c3': 'b'}, 'w')     # white blocked
    assert g.winner() == 'b'
