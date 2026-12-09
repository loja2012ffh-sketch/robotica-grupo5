"""Portuguese classical draughts, course rule set (Challenge 1.1 and 1.2), and the game state.

Declared rule set (FR-08):
  * men move one square diagonally forward and capture forwards and backwards;
  * capture is compulsory, chains continue, the same piece may not be jumped twice, captured
    pieces stay on the board (they block) until the chain is complete;
  * majority rule: only the sequences capturing the most pieces are legal;
  * a man that ENDS its move on the far row is promoted (exchanged for a dama from the reserve);
  * dama: single-square dama (moves and captures one square in the four diagonals), declared
    as allowed by 1.2.
The game-playing intelligence is not assessed: the robot plays the first legal move.

Pieces: 'w', 'b' men; 'W', 'B' damas. White starts on ranks 1-3 and moves up.
Move notation: 'c3-d4' (simple), 'c3xe5' / 'c3xe5xg7' (capture).
"""

import json

FILES = 'abcdefgh'
DIAGONALS = ((1, 1), (-1, 1), (1, -1), (-1, -1))       # (file, rank) steps


def square(i, j):
    return FILES[i] + str(j + 1)


def parse(sq):
    sq = sq.strip().lower()
    if len(sq) != 2 or sq[0] not in FILES or sq[1] not in '12345678':
        raise ValueError(f'not a square: {sq!r}')
    return FILES.index(sq[0]), int(sq[1]) - 1


def colour(piece):
    return piece.lower()


def opponent(side):
    return 'b' if side == 'w' else 'w'


class Move:
    def __init__(self, path, captured=()):
        self.path = list(path)
        self.captured = list(captured)

    @property
    def is_capture(self):
        return bool(self.captured)

    def __str__(self):
        return ('x' if self.captured else '-').join(self.path)

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(str(self))


def initial_board():
    board = {}
    for j in range(8):
        for i in range(8):
            if (i + j) % 2 == 0:
                if j <= 2:
                    board[square(i, j)] = 'w'
                elif j >= 5:
                    board[square(i, j)] = 'b'
    return board


class Game:
    """Board state, side to move, and the bookkeeping of the physical cell (bin, reserve)."""

    def __init__(self, board=None, turn='w', bin_used=0, reserve_used=None, history=None):
        self.board = dict(initial_board() if board is None else board)
        self.turn = turn
        self.bin_used = bin_used                       # pieces already in the capture bin
        self.reserve_used = reserve_used or {'w': 0, 'b': 0}
        self.history = history or []

    # --- persistence -----------------------------------------------------------
    def to_json(self):
        return {'board': self.board, 'turn': self.turn, 'bin_used': self.bin_used,
                'reserve_used': self.reserve_used, 'history': self.history}

    @classmethod
    def from_json(cls, d):
        return cls(d['board'], d['turn'], d.get('bin_used', 0), d.get('reserve_used'), d.get('history'))

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_json(), f, indent=1, sort_keys=True)

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls.from_json(json.load(f))

    # --- rules -----------------------------------------------------------------
    def _forward(self, side):
        return 1 if side == 'w' else -1

    def _captures_from(self, sq, piece, board, jumped):
        """Every maximal capture chain of `piece` from `sq` (single-square capture, both pieces)."""
        i, j = parse(sq)
        chains = []
        for di, dj in DIAGONALS:
            mi, mj, li, lj = i + di, j + dj, i + 2 * di, j + 2 * dj
            if not (0 <= li < 8 and 0 <= lj < 8):
                continue
            mid, land = square(mi, mj), square(li, lj)
            victim = board.get(mid)
            if victim is None or colour(victim) == colour(piece) or mid in jumped or land in board:
                continue
            # move the capturer; the victim stays on the board (it blocks) until the chain ends
            b2 = dict(board)
            del b2[sq]
            b2[land] = piece
            rest = self._captures_from(land, piece, b2, jumped + [mid])
            if rest:
                chains += [([land] + path, [mid] + caps) for path, caps in rest]
            else:
                chains.append(([land], [mid]))
        return chains

    def legal_moves(self, side=None):
        side = side or self.turn
        captures = []
        for sq, piece in self.board.items():
            if colour(piece) != side:
                continue
            for path, caps in self._captures_from(sq, piece, self.board, []):
                captures.append(Move([sq] + path, caps))
        if captures:                                   # compulsory, majority rule
            most = max(len(m.captured) for m in captures)
            return sorted({m for m in captures if len(m.captured) == most}, key=str)
        moves = []
        for sq, piece in self.board.items():
            if colour(piece) != side:
                continue
            i, j = parse(sq)
            steps = DIAGONALS if piece.isupper() else [(di, self._forward(side)) for di in (1, -1)]
            for di, dj in steps:
                ti, tj = i + di, j + dj
                if 0 <= ti < 8 and 0 <= tj < 8 and square(ti, tj) not in self.board:
                    moves.append(Move([sq, square(ti, tj)]))
        return sorted(moves, key=str)

    def parse_move(self, text):
        """The legal move written as text, or ValueError saying why it is refused (FR-08)."""
        text = text.strip().lower().replace(' ', '')
        sep = 'x' if 'x' in text else '-'
        path = text.split(sep)
        for sq in path:
            parse(sq)
        legal = self.legal_moves()
        for m in legal:
            if m.path == path:
                return m
        if path[0] not in self.board:
            raise ValueError(f'no piece on {path[0]}')
        if colour(self.board[path[0]]) != self.turn:
            raise ValueError(f'{path[0]} is not a {"white" if self.turn == "w" else "black"} piece: '
                             f'{"white" if self.turn == "w" else "black"} to move')
        if any(m.is_capture for m in legal):
            raise ValueError('capture is compulsory (majority rule): legal are '
                             + ', '.join(str(m) for m in legal))
        raise ValueError(f'illegal move {text}: legal are ' + ', '.join(str(m) for m in legal))

    def promotes(self, move):
        return self.promotes_piece(self.board[move.path[0]], move.path[-1])

    def apply(self, move):
        piece = self.board.pop(move.path[0])
        for sq in move.captured:
            del self.board[sq]
        if self.promotes_piece(piece, move.path[-1]):
            piece = piece.upper()
        self.board[move.path[-1]] = piece
        self.history.append(str(move))
        self.turn = opponent(self.turn)

    @staticmethod
    def promotes_piece(piece, dest):
        if piece.isupper():
            return False
        return parse(dest)[1] == (7 if piece == 'w' else 0)

    def winner(self):
        """The winner if the side to move has no piece or no legal move, else None."""
        if not self.legal_moves():
            return opponent(self.turn)
        return None

    def text(self):
        rows = []
        for j in range(7, -1, -1):
            row = f'{j + 1} '
            for i in range(8):
                sq = square(i, j)
                row += ' ' + (self.board.get(sq, '.') if (i + j) % 2 == 0 else ' ')
            rows.append(row)
        rows.append('   ' + ' '.join(FILES))
        return '\n'.join(rows)
