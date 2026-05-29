"""
minimax.py
----------
Pure Minimax search — the grandfather of all game-tree search algorithms.

HOW IT WORKS
────────────
Minimax imagines the full game tree from the current position to the very
end of the game.  Two players take turns:

  MAX (us, +1) always picks the move that leads to the HIGHEST score.
  MIN (them, -1) always picks the move that leads to the LOWEST score.

Both players play perfectly, so the score that bubbles up to the root is
the "true" value of a position — assuming optimal play from both sides.

COMPLEXITY
──────────
Time:   O(b^d)  where b = branching factor, d = depth of the game tree
Space:  O(b·d)  (the recursion stack + one level of children at a time)

Because it explores every possible game, Minimax is only practical for
small games like Tic-Tac-Toe (≈ 9! = 362 880 leaf nodes at most).
"""

from __future__ import annotations
from typing import Any, Optional, Tuple
from game import Game


# ──────────────────────────────────────────────────────────────────────────────
# Core recursive Minimax
# ──────────────────────────────────────────────────────────────────────────────

def minimax(game: Game,
            state: Any,
            depth: int = 0) -> Tuple[float, Optional[Any]]:
    """
    Recursively compute the minimax value of *state*.

    Parameters
    ──────────
    game   : the Game object (provides rules + terminal check)
    state  : current board state
    depth  : how deep we are (used only for tracking, not cutting off)

    Returns
    ───────
    (score, best_move)
      score     – the minimax value of the state
      best_move – the move that achieves that score (None at terminal nodes)
    """

    # ── Base case: the game is over ──────────────────────────────────────────
    if game.is_terminal(state):
        return game.evaluate(state), None

    player = game.current_player(state)
    moves  = game.legal_moves(state)

    best_move  = None
    best_score = float('-inf') if player == +1 else float('+inf')

    for move in moves:
        child_state           = game.make_move(state, move)
        child_score, _        = minimax(game, child_state, depth + 1)

        # ── MAX player picks the highest score ───────────────────────────────
        if player == +1 and child_score > best_score:
            best_score = child_score
            best_move  = move

        # ── MIN player picks the lowest score ────────────────────────────────
        elif player == -1 and child_score < best_score:
            best_score = child_score
            best_move  = move

    return best_score, best_move


# ──────────────────────────────────────────────────────────────────────────────
# Convenience wrapper that also counts nodes explored
# ──────────────────────────────────────────────────────────────────────────────

class MinimaxAgent:
    """
    A thin wrapper around minimax() that remembers how many nodes it visited.
    Useful for comparing efficiency against Alpha-Beta.
    """

    def __init__(self, game: Game):
        self.game        = game
        self.nodes_seen  = 0          # reset before each search

    def _minimax(self, state: Any, depth: int = 0) -> Tuple[float, Optional[Any]]:
        self.nodes_seen += 1

        if self.game.is_terminal(state):
            return self.game.evaluate(state), None

        player = self.game.current_player(state)
        moves  = self.game.legal_moves(state)

        best_move  = None
        best_score = float('-inf') if player == +1 else float('+inf')

        for move in moves:
            child_state    = self.game.make_move(state, move)
            child_score, _ = self._minimax(child_state, depth + 1)

            if player == +1 and child_score > best_score:
                best_score, best_move = child_score, move
            elif player == -1 and child_score < best_score:
                best_score, best_move = child_score, move

        return best_score, best_move

    def choose_move(self, state: Any) -> Tuple[float, Optional[Any], int]:
        """
        Run a full Minimax search from *state*.

        Returns
        ───────
        (score, best_move, nodes_explored)
        """
        self.nodes_seen = 0
        score, move = self._minimax(state)
        return score, move, self.nodes_seen
