"""Tic-tac-toe (Challenge 1.1) and the supply places (FR-05, FR-06). No ROS, no robot.

    g = Game.new('O', empty=['x2'])     # the robot plays O; x2 was left empty by hand
    g.opponent('b2')                    # validated: cell exists and is empty, opponent's turn,
                                        # game not over (FR-06); ValueError(reason) otherwise
    cell = g.choose()                   # a legal cell for the robot (the game AI is not assessed)
    slot = g.next_supply()              # the robot's next occupied supply place (FR-05 a, c)
    g.robot(cell, slot)                 # recorded once the mark is placed
    g.result()                          # None while it goes on, else 'X', 'O' or 'draw'

The state is a plain dict, saved as JSON between commands (game.file).
"""

import json
import os
import random

CELLS = [f + r for r in '123' for f in 'abc']
LINES = [['a1', 'b1', 'c1'], ['a2', 'b2', 'c2'], ['a3', 'b3', 'c3'],
         ['a1', 'a2', 'a3'], ['b1', 'b2', 'b3'], ['c1', 'c2', 'c3'],
         ['a1', 'b2', 'c3'], ['c1', 'b2', 'a3']]
SUPPLY = {'X': [f'x{k}' for k in range(1, 6)], 'O': [f'o{k}' for k in range(1, 5)]}


class Game:
    def __init__(self, state):
        self.s = state

    # --- state ------------------------------------------------------------------
    @classmethod
    def new(cls, robot_mark, empty=()):
        robot_mark = robot_mark.upper()
        if robot_mark not in ('X', 'O'):
            raise ValueError(f'the robot plays X or O, not {robot_mark!r}')
        empty = [e.lower() for e in empty]
        for e in empty:
            if e not in SUPPLY['X'] + SUPPLY['O']:
                raise ValueError(f'not a supply place: {e!r} (x1..x5, o1..o4)')
        return cls({'robot': robot_mark, 'cells': {c: None for c in CELLS}, 'turn': 'X',
                    'moves': [], 'supply_empty': sorted(set(empty))})

    @classmethod
    def load(cls, path):
        with open(os.path.expanduser(path), encoding='utf-8') as f:
            return cls(json.load(f))

    def save(self, path):
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.s, f, indent=1)

    @property
    def robot_mark(self):
        return self.s['robot']

    @property
    def opponent_mark(self):
        return 'O' if self.s['robot'] == 'X' else 'X'

    # --- rules ------------------------------------------------------------------------
    def result(self):
        c = self.s['cells']
        for line in LINES:
            marks = {c[k] for k in line}
            if len(marks) == 1 and None not in marks:
                return marks.pop()
        if all(c[k] is not None for k in CELLS):
            return 'draw'
        return None

    def outcome_text(self):
        r = self.result()
        if r is None:
            return f'game on, {self.s["turn"]} to play'
        if r == 'draw':
            return 'DRAW'
        return 'ROBOT WINS' if r == self.robot_mark else 'ROBOT LOSES (opponent wins)'

    def check(self, cell, mark):
        """Reason why `mark` cannot play `cell` now, or None (FR-06)."""
        if self.result() is not None:
            return f'the game is over ({self.outcome_text()})'
        cell = cell.strip().lower()
        if cell not in CELLS:
            return f'{cell!r} is not a cell (a1 .. c3)'
        if self.s['turn'] != mark:
            return f'not {mark}\'s turn: {self.s["turn"]} to play'
        if self.s['cells'][cell] is not None:
            return f'{cell} is occupied by {self.s["cells"][cell]}'
        return None

    def _play(self, cell, mark, who, slot=None):
        reason = self.check(cell, mark)
        if reason:
            raise ValueError(reason)
        cell = cell.strip().lower()
        self.s['cells'][cell] = mark
        self.s['moves'].append({'who': who, 'mark': mark, 'cell': cell, 'supply': slot})
        self.s['turn'] = 'O' if mark == 'X' else 'X'

    def opponent(self, cell):
        self._play(cell, self.opponent_mark, 'opponent')

    def robot(self, cell, slot):
        self._play(cell, self.robot_mark, 'robot', slot)

    def legal(self):
        if self.result() is not None:
            return []
        return [c for c in CELLS if self.s['cells'][c] is None]

    def choose(self, rng=random):
        """A legal cell for the robot: win now, else block, else at random (FR-06)."""
        if self.s['turn'] != self.robot_mark:
            raise ValueError(f'not the robot\'s turn: {self.s["turn"]} to play')
        free = self.legal()
        if not free:
            raise ValueError(f'no move: {self.outcome_text()}')
        for mark in (self.robot_mark, self.opponent_mark):
            for line in LINES:
                values = [self.s['cells'][k] for k in line]
                if values.count(mark) == 2 and values.count(None) == 1:
                    return line[values.index(None)]
        return rng.choice(free)

    # --- supply (FR-05) -----------------------------------------------------------------
    def used_supply(self):
        return [m['supply'] for m in self.s['moves'] if m.get('supply')] + list(self.s['supply_empty'])

    def next_supply(self, mark=None):
        """The first supply place of `mark` (default: the robot's) that still holds a mark."""
        mark = (mark or self.robot_mark).upper()
        used = set(self.used_supply())
        for slot in SUPPLY[mark]:
            if slot not in used:
                return slot
        raise ValueError(f'the {mark} supply is empty: no mark to grasp')

    def supply_check(self, slot):
        """Reason why `slot` cannot be grasped now, or None (FR-05 c)."""
        slot = slot.strip().lower()
        if slot not in SUPPLY['X'] + SUPPLY['O']:
            return f'{slot!r} is not a supply place (x1..x5, o1..o4)'
        if slot in self.used_supply():
            return f'supply place {slot} is empty'
        return None

    def show(self):
        c = self.s['cells']
        rows = []
        for r in '321':
            rows.append(f' {r} ' + ' '.join(c[f + r] or '.' for f in 'abc'))
        rows.append('   a b c')
        rows.append(f'robot {self.robot_mark}; {self.outcome_text()}; supply used: '
                    + (', '.join(self.used_supply()) or 'none'))
        return '\n'.join(rows)
