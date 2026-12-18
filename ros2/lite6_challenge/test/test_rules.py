import pytest

from lite6_challenge.rules import Game


def test_turns_and_illegal_moves():
    g = Game.new('O')
    assert g.check('b2', 'O') is not None          # X plays first
    g.opponent('b2')
    for cell, why in (('b2', 'occupied'), ('d4', 'not a cell'), ('a4', 'not a cell')):
        with pytest.raises(ValueError, match=why):
            g.robot(cell, 'o1')
    with pytest.raises(ValueError, match='turn'):
        g.opponent('a1')                           # opponent twice


def test_win_loss_draw():
    g = Game.new('X')
    for r, o in (('a1', 'a3'), ('b1', 'b3')):
        g.robot(r, 'x1')
        g.opponent(o)
    assert g.choose() == 'c1'                      # wins now
    g.robot('c1', 'x3')
    assert g.result() == 'X' and g.outcome_text() == 'ROBOT WINS'
    with pytest.raises(ValueError, match='over'):
        g.opponent('c3')

    g = Game.new('X')
    for r, o in (('a1', 'a3'), ('b1', 'b3')):
        g.robot(r, 'x1')
        g.opponent(o)
    g.robot('c2', 'x3')
    g.opponent('c3')
    assert 'LOSES' in g.outcome_text()

    g = Game.new('X')
    for k, cell in enumerate(['a1', 'b2', 'c1', 'b1', 'b3', 'a2', 'c2', 'c3', 'a3']):
        (g.robot(cell, None) if k % 2 == 0 else g.opponent(cell))
    assert g.result() == 'draw'


def test_block_and_supply():
    g = Game.new('O', empty=['o1', 'o3'])
    g.opponent('a1')
    g.robot('b2', g.next_supply())                 # o2
    g.opponent('b1')
    assert g.choose() == 'c1'                      # blocks
    assert g.next_supply() == 'o4'
    assert 'empty' in g.supply_check('o2')
    g.robot('c1', 'o4')
    g.opponent('a2')
    with pytest.raises(ValueError, match='supply is empty'):
        g.next_supply()
