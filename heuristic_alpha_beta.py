"""
heuristic_alpha_beta.py
-----------------------
Heuristic (Depth-Limited) Alpha-Beta Search.

THE PROBLEM WITH EXACT SEARCH
──────────────────────────────
For games like Connect Four or Chess, the game tree is astronomically large.
Even Alpha-Beta can't search all the way to the end of the game in
reasonable time.

THE SOLUTION: DEPTH LIMIT + HEURISTIC EVALUATION
─────────────────────────────────────────────────
We cut the search off at a fixed depth (or by a time budget), and at the
frontier we call a *heuristic evaluation function* — a human-designed
formula that estimates how good the position is without solving it exactly.

Good heuristics capture domain knowledge:
  - In chess: material count, piece mobility, king safety, …
  - In Connect Four: centre control, open "windows" of 3, …

ITERATIVE DEEPENING
───────────────────
Instead of picking a fixed depth upfront, Iterative Deepening gradually
increases the depth (1, 2, 3, …) and keeps the best answer from the last
completed depth.  This means:
  • We always have *some* answer ready if time runs out.
  • Move ordering from shallower searches dramatically speeds up deeper ones.

MOVE ORDERING
─────────────
We add a simple move-ordering step: before expanding, we do a shallow
one-ply evaluation of each move and sort them so that the most promising
moves are tried first.  This maximises pruning.
"""

from __future__ import annotations
import time
from typing import Any, Callable, List, Optional, Tuple
from game import Game


# ──────────────────────────────────────────────────────────────────────────────
# Depth-limited Alpha-Beta with a heuristic
# ──────────────────────────────────────────────────────────────────────────────

def heuristic_alpha_beta(
        game: Game,
        state: Any,
        depth_limit: int,
        heuristic: Callable[[Any], float],
        alpha: float = float('-inf'),
        beta:  float = float('+inf'),
        current_depth: int = 0) -> Tuple[float, Optional[Any]]:
    """
    Depth-limited Alpha-Beta search with a custom heuristic function.

    Parameters
    ──────────
    game          : the Game object
    state         : current board state
    depth_limit   : stop searching any deeper than this
    heuristic     : function(state) → float, called at the horizon
    alpha, beta   : pruning bounds (passed through the recursion)
    current_depth : how deep we currently are (starts at 0)

    Returns
    ───────
    (estimated_score, best_move)
    """

    # ── Stop when the game is truly over ─────────────────────────────────────
    if game.is_terminal(state):
        return game.evaluate(state), None

    # ── Stop at the depth horizon — ask the heuristic ─────────────────────────
    if current_depth >= depth_limit:
        return heuristic(state), None

    player = game.current_player(state)
    moves  = game.legal_moves(state)

    # ── Simple move ordering: try moves that look good first ─────────────────
    # We estimate each move's value with a shallow heuristic call.
    # This is cheap and greatly improves pruning in deeper searches.
    def move_priority(move):
        child = game.make_move(state, move)
        return heuristic(child)

    if player == +1:
        # MAX wants moves sorted high → low so it finds good moves early
        moves = sorted(moves, key=move_priority, reverse=True)
    else:
        # MIN wants moves sorted low → high
        moves = sorted(moves, key=move_priority, reverse=False)

    best_move = None

    if player == +1:
        best_score = float('-inf')
        for move in moves:
            child_state    = game.make_move(state, move)
            child_score, _ = heuristic_alpha_beta(
                game, child_state, depth_limit, heuristic,
                alpha, beta, current_depth + 1)

            if child_score > best_score:
                best_score = child_score
                best_move  = move

            alpha = max(alpha, best_score)
            if best_score >= beta:
                break   # β cut-off

    else:
        best_score = float('+inf')
        for move in moves:
            child_state    = game.make_move(state, move)
            child_score, _ = heuristic_alpha_beta(
                game, child_state, depth_limit, heuristic,
                alpha, beta, current_depth + 1)

            if child_score < best_score:
                best_score = child_score
                best_move  = move

            beta = min(beta, best_score)
            if best_score <= alpha:
                break   # α cut-off

    return best_score, best_move


# ──────────────────────────────────────────────────────────────────────────────
# Agent with iterative deepening + optional time budget
# ──────────────────────────────────────────────────────────────────────────────

class HeuristicAlphaBetaAgent:
    """
    Heuristic Alpha-Beta with iterative deepening.

    You can cap it by:
      • max_depth     – never search deeper than this
      • time_limit_s  – stop when wall-clock seconds exceed this
    """

    def __init__(self,
                 game: Game,
                 heuristic: Optional[Callable] = None,
                 max_depth: int = 6,
                 time_limit_s: float = 5.0):
        self.game        = game
        self.max_depth   = max_depth
        self.time_limit  = time_limit_s
        self.nodes_seen  = 0
        self.depth_reached = 0

        # If no heuristic is given, fall back to terminal evaluation
        self.heuristic = heuristic or game.evaluate

    def _search(self,
                state: Any,
                depth_limit: int,
                alpha: float,
                beta: float,
                current_depth: int) -> Tuple[float, Optional[Any]]:

        self.nodes_seen += 1

        if self.game.is_terminal(state):
            return self.game.evaluate(state), None

        if current_depth >= depth_limit:
            return self.heuristic(state), None

        player = self.game.current_player(state)
        moves  = self.game.legal_moves(state)

        # Move ordering (shallow heuristic sort)
        def move_priority(m):
            return self.heuristic(self.game.make_move(state, m))

        if player == +1:
            moves = sorted(moves, key=move_priority, reverse=True)
        else:
            moves = sorted(moves, key=move_priority)

        best_move = None

        if player == +1:
            best_score = float('-inf')
            for move in moves:
                child_state    = self.game.make_move(state, move)
                child_score, _ = self._search(
                    child_state, depth_limit, alpha, beta, current_depth + 1)
                if child_score > best_score:
                    best_score, best_move = child_score, move
                alpha = max(alpha, best_score)
                if best_score >= beta:
                    break
        else:
            best_score = float('+inf')
            for move in moves:
                child_state    = self.game.make_move(state, move)
                child_score, _ = self._search(
                    child_state, depth_limit, alpha, beta, current_depth + 1)
                if child_score < best_score:
                    best_score, best_move = child_score, move
                beta = min(beta, best_score)
                if best_score <= alpha:
                    break

        return best_score, best_move

    def choose_move(self,
                    state: Any,
                    verbose: bool = False) -> Tuple[float, Optional[Any], int, int]:
        """
        Iteratively deepen from depth=1 up to max_depth (or time limit).

        Returns
        ───────
        (score, best_move, nodes_explored, deepest_depth_completed)
        """
        self.nodes_seen    = 0
        self.depth_reached = 0

        best_score = None
        best_move  = None
        deadline   = time.time() + self.time_limit

        for depth in range(1, self.max_depth + 1):
            if time.time() >= deadline:
                if verbose:
                    print(f"  [HAB] Time limit hit at depth {depth}, "
                          f"using depth-{self.depth_reached} result.")
                break

            score, move = self._search(
                state, depth, float('-inf'), float('+inf'), 0)

            # Only update if we completed the full depth (not time-cut)
            if move is not None or best_move is None:
                best_score     = score
                best_move      = move
                self.depth_reached = depth

            if verbose:
                print(f"  [HAB] Depth {depth}: score={score:.3f}, "
                      f"move={move}, nodes={self.nodes_seen}")

        return best_score, best_move, self.nodes_seen, self.depth_reached
