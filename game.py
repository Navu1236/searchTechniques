"""
game.py
-------
Defines the abstract Game interface and two concrete games:
  - TicTacToe  (3×3, perfect for Minimax & Alpha-Beta)
  - ConnectFour (6×7, used to show Heuristic Alpha-Beta & MCTS)

Every algorithm in this project talks to the game through the same
interface, so you can drop in a new game without touching the solvers.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple
import copy


# ──────────────────────────────────────────────────────────────────────────────
# Abstract interface every game must satisfy
# ──────────────────────────────────────────────────────────────────────────────

class Game(ABC):
    """
    Lightweight game interface.

    KEY CONVENTIONS
    ───────────────
    • A "state"  is whatever data fully describes the board at one moment.
    • A "move"   is whatever you pass to make_move() to advance the state.
    • "current_player" returns +1 (MAX) or -1 (MIN).
    • "evaluate" returns a score from MAX's perspective:
        +1  → MAX wins
        -1  → MIN wins
         0  → draw / not terminal
    """

    @abstractmethod
    def initial_state(self) -> Any:
        """Return the starting board state."""

    @abstractmethod
    def current_player(self, state: Any) -> int:
        """Return +1 if it's MAX's turn, -1 if it's MIN's turn."""

    @abstractmethod
    def legal_moves(self, state: Any) -> List[Any]:
        """Return every move that is legal from this state."""

    @abstractmethod
    def make_move(self, state: Any, move: Any) -> Any:
        """Apply move to state and return the *new* state (non-destructive)."""

    @abstractmethod
    def is_terminal(self, state: Any) -> bool:
        """Return True when the game is over (win, loss, or draw)."""

    @abstractmethod
    def evaluate(self, state: Any) -> float:
        """
        Terminal utility from MAX's perspective.
        May also be called mid-game for heuristic evaluation.
        """

    @abstractmethod
    def display(self, state: Any) -> str:
        """Human-readable board string."""


# ──────────────────────────────────────────────────────────────────────────────
# Tic-Tac-Toe  (3 × 3)
# ──────────────────────────────────────────────────────────────────────────────

class TicTacToe(Game):
    """
    Classic 3×3 Tic-Tac-Toe.

    State layout
    ────────────
    A flat tuple of 9 integers representing the board:
      indices   0 1 2
                3 4 5
                6 7 8

      +1  → 'X' (MAX player)
      -1  → 'O' (MIN player)
       0  → empty cell
    The 10th element (index 9) is whose turn it is: +1 or -1.

    A move is simply the cell index (0-8) where the current player places.
    """

    WINNING_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
        (0, 4, 8), (2, 4, 6),              # diagonals
    ]

    def initial_state(self) -> Tuple:
        # 9 empty cells + current player = +1 (X goes first)
        return (0, 0, 0,
                0, 0, 0,
                0, 0, 0,
                +1)

    def current_player(self, state: Tuple) -> int:
        return state[9]

    def legal_moves(self, state: Tuple) -> List[int]:
        return [i for i in range(9) if state[i] == 0]

    def make_move(self, state: Tuple, move: int) -> Tuple:
        board = list(state)
        board[move] = board[9]          # place current player's mark
        board[9] = -board[9]            # switch turns
        return tuple(board)

    def _winner(self, state: Tuple) -> int:
        """Return +1 if X won, -1 if O won, 0 otherwise."""
        for a, b, c in self.WINNING_LINES:
            if state[a] == state[b] == state[c] != 0:
                return state[a]
        return 0

    def is_terminal(self, state: Tuple) -> bool:
        return self._winner(state) != 0 or 0 not in state[:9]

    def evaluate(self, state: Tuple) -> float:
        winner = self._winner(state)
        if winner == +1:
            return +1.0
        if winner == -1:
            return -1.0
        return 0.0

    def display(self, state: Tuple) -> str:
        symbols = {+1: "X", -1: "O", 0: "."}
        rows = []
        for row in range(3):
            cells = [symbols[state[row * 3 + col]] for col in range(3)]
            rows.append(" | ".join(cells))
        divider = "-" * 9
        return f"\n{divider}\n".join(rows)

    def heuristic_evaluate(self, state: Tuple) -> float:
        """
        Mid-game heuristic used by Heuristic Alpha-Beta.

        Scoring idea:
          Count lines where only MAX ('X') pieces appear (no 'O').
          Subtract lines where only MIN ('O') pieces appear.
          Weight by how many pieces are already in that line.
        """
        if self.is_terminal(state):
            return self.evaluate(state)

        score = 0.0
        for a, b, c in self.WINNING_LINES:
            line = [state[a], state[b], state[c]]
            x_count = line.count(+1)
            o_count = line.count(-1)
            if x_count > 0 and o_count == 0:
                score += x_count          # e.g. two-in-a-row = +2
            elif o_count > 0 and x_count == 0:
                score -= o_count
        return score / 10.0               # normalise to roughly [-1, +1]


# ──────────────────────────────────────────────────────────────────────────────
# Connect Four  (6 rows × 7 columns)
# ──────────────────────────────────────────────────────────────────────────────

class ConnectFour(Game):
    """
    Connect Four on a standard 6×7 grid.

    State layout
    ────────────
    A tuple of 42 integers (row-major: row 0 = bottom) + 1 turn indicator.
    A move is a column index (0-6).  Pieces drop to the lowest free cell.

    This game is too large for plain Minimax, so it's mainly used to
    demonstrate Heuristic Alpha-Beta and MCTS.
    """

    ROWS = 6
    COLS = 7

    def initial_state(self) -> Tuple:
        return tuple([0] * (self.ROWS * self.COLS)) + (+1,)

    def _idx(self, row: int, col: int) -> int:
        return row * self.COLS + col

    def current_player(self, state: Tuple) -> int:
        return state[-1]

    def legal_moves(self, state: Tuple) -> List[int]:
        # A column is playable if its top cell (row ROWS-1) is empty
        return [col for col in range(self.COLS)
                if state[self._idx(self.ROWS - 1, col)] == 0]

    def make_move(self, state: Tuple, col: int) -> Tuple:
        board = list(state)
        player = board[-1]
        # Drop piece to the lowest empty row in this column
        for row in range(self.ROWS):
            if board[self._idx(row, col)] == 0:
                board[self._idx(row, col)] = player
                break
        board[-1] = -player
        return tuple(board)

    def _check_winner(self, state: Tuple) -> int:
        """Return +1, -1, or 0."""
        board = state[:-1]
        R, C = self.ROWS, self.COLS

        def at(r, c):
            return board[r * C + c]

        for r in range(R):
            for c in range(C):
                piece = at(r, c)
                if piece == 0:
                    continue
                # Check right, up, up-right, up-left
                for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
                    try:
                        if all(
                            0 <= r + dr * k < R and
                            0 <= c + dc * k < C and
                            at(r + dr * k, c + dc * k) == piece
                            for k in range(4)
                        ):
                            return piece
                    except IndexError:
                        pass
        return 0

    def is_terminal(self, state: Tuple) -> bool:
        return (self._check_winner(state) != 0 or
                0 not in state[:-1])

    def evaluate(self, state: Tuple) -> float:
        winner = self._check_winner(state)
        return float(winner)

    def heuristic_evaluate(self, state: Tuple) -> float:
        """
        Heuristic for Connect Four.

        Scores based on:
          - Centre column control (centre pieces are more flexible)
          - Counting open lines of 2 and 3 for each player
        """
        if self.is_terminal(state):
            return self.evaluate(state)

        board = state[:-1]
        R, C = self.ROWS, self.COLS
        score = 0.0

        # ── Centre column preference ──
        centre_col = C // 2
        centre_pieces = [board[self._idx(r, centre_col)] for r in range(R)]
        score += centre_pieces.count(+1) * 0.1
        score -= centre_pieces.count(-1) * 0.1

        # ── Count "open windows" of length 4 ──
        def score_window(window):
            x = window.count(+1)
            o = window.count(-1)
            if x > 0 and o > 0:
                return 0.0         # blocked window, worthless
            if x == 3:
                return 0.5
            if x == 2:
                return 0.1
            if o == 3:
                return -0.5
            if o == 2:
                return -0.1
            return 0.0

        def at(r, c):
            return board[r * C + c]

        for r in range(R):
            for c in range(C):
                for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
                    window = []
                    valid = True
                    for k in range(4):
                        nr, nc = r + dr * k, c + dc * k
                        if 0 <= nr < R and 0 <= nc < C:
                            window.append(at(nr, nc))
                        else:
                            valid = False
                            break
                    if valid:
                        score += score_window(window)

        return max(-1.0, min(1.0, score))

    def display(self, state: Tuple) -> str:
        symbols = {+1: "X", -1: "O", 0: "."}
        lines = []
        for row in range(self.ROWS - 1, -1, -1):  # top to bottom visually
            cells = [symbols[state[self._idx(row, col)]]
                     for col in range(self.COLS)]
            lines.append(" ".join(cells))
        lines.append(" ".join(str(c) for c in range(self.COLS)))  # column nums
        return "\n".join(lines)
