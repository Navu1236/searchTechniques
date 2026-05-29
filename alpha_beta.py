"""
alpha_beta.py
-------------
Alpha-Beta Pruning — Minimax with a clever shortcut.

THE INSIGHT
───────────
When we're searching the game tree, we can sometimes prove that a subtree
can *never* affect the final decision — so we skip it entirely.

We track two bounds as we search:
  α (alpha) – the best score MAX has found so far (starts at -∞)
  β (beta)  – the best score MIN has found so far (starts at +∞)

At any node:
  • If it's MAX's turn and the child score ≥ β, MIN would never let us
    reach this node (MIN already has a better option), so we PRUNE (break).
  • If it's MIN's turn and the child score ≤ α, MAX would never let us
    reach this node, so we PRUNE.

RESULT
──────
Alpha-Beta finds the *exact same answer* as Minimax, but visits far fewer
nodes — roughly O(b^(d/2)) in the best case vs O(b^d) for plain Minimax.
That means it can search roughly twice as deep in the same time!

MOVE ORDERING
─────────────
The efficiency of pruning depends heavily on the order we try moves.
Best case (already-sorted moves): O(b^(d/2)) nodes.
Worst case (reversed ordering):  O(b^d)   nodes (no pruning at all).
"""

from __future__ import annotations
from typing import Any, List, Optional, Tuple
from game import Game


# ──────────────────────────────────────────────────────────────────────────────
# Core Alpha-Beta search
# ──────────────────────────────────────────────────────────────────────────────

def alpha_beta(game: Game,
               state: Any,
               alpha: float = float('-inf'),
               beta:  float = float('+inf'),
               depth: int   = 0) -> Tuple[float, Optional[Any]]:
    """
    Alpha-Beta pruning search.

    Parameters
    ──────────
    game  : the Game object
    state : current board state
    alpha : best score MAX can guarantee so far (lower bound for MAX)
    beta  : best score MIN can guarantee so far (upper bound for MIN)
    depth : current search depth (informational only here)

    Returns
    ───────
    (score, best_move)
    """

    # ── Base case ─────────────────────────────────────────────────────────────
    if game.is_terminal(state):
        return game.evaluate(state), None

    player = game.current_player(state)
    moves  = game.legal_moves(state)

    best_move = None

    if player == +1:
        # ── MAX node: try to push alpha up ───────────────────────────────────
        best_score = float('-inf')

        for move in moves:
            child_state    = game.make_move(state, move)
            child_score, _ = alpha_beta(game, child_state, alpha, beta, depth + 1)

            if child_score > best_score:
                best_score = child_score
                best_move  = move

            alpha = max(alpha, best_score)

            # ── β cut-off: MIN already has a better path elsewhere ────────────
            if best_score >= beta:
                break     # prune the remaining siblings

    else:
        # ── MIN node: try to push beta down ──────────────────────────────────
        best_score = float('+inf')

        for move in moves:
            child_state    = game.make_move(state, move)
            child_score, _ = alpha_beta(game, child_state, alpha, beta, depth + 1)

            if child_score < best_score:
                best_score = child_score
                best_move  = move

            beta = min(beta, best_score)

            # ── α cut-off: MAX already has a better path elsewhere ────────────
            if best_score <= alpha:
                break     # prune the remaining siblings

    return best_score, best_move


# ──────────────────────────────────────────────────────────────────────────────
# Agent wrapper with node counting
# ──────────────────────────────────────────────────────────────────────────────

class AlphaBetaAgent:
    """
    Wraps alpha_beta() and counts nodes to compare against MinimaxAgent.
    """

    def __init__(self, game: Game):
        self.game       = game
        self.nodes_seen = 0

    def _search(self,
                state: Any,
                alpha: float,
                beta:  float,
                depth: int) -> Tuple[float, Optional[Any]]:
        self.nodes_seen += 1

        if self.game.is_terminal(state):
            return self.game.evaluate(state), None

        player = self.game.current_player(state)
        moves  = self.game.legal_moves(state)
        best_move = None

        if player == +1:
            best_score = float('-inf')
            for move in moves:
                child_state    = self.game.make_move(state, move)
                child_score, _ = self._search(child_state, alpha, beta, depth + 1)
                if child_score > best_score:
                    best_score, best_move = child_score, move
                alpha = max(alpha, best_score)
                if best_score >= beta:
                    break   # β cut-off
        else:
            best_score = float('+inf')
            for move in moves:
                child_state    = self.game.make_move(state, move)
                child_score, _ = self._search(child_state, alpha, beta, depth + 1)
                if child_score < best_score:
                    best_score, best_move = child_score, move
                beta = min(beta, best_score)
                if best_score <= alpha:
                    break   # α cut-off

        return best_score, best_move

    def choose_move(self, state: Any) -> Tuple[float, Optional[Any], int]:
        """
        Returns (score, best_move, nodes_explored).
        """
        self.nodes_seen = 0
        score, move = self._search(state, float('-inf'), float('+inf'), 0)
        return score, move, self.nodes_seen
