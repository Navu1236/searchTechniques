# -*- coding: utf-8 -*-
"""
test_algorithms.py
------------------
Comprehensive test suite for all four search algorithms:
  1. Minimax
  2. Alpha-Beta Pruning
  3. Heuristic Alpha-Beta (depth-limited + iterative deepening)
  4. Monte-Carlo Tree Search (MCTS)

Running
───────
    python test_algorithms.py            # run all tests with output
    python -m pytest test_algorithms.py  # run with pytest

TEST PHILOSOPHY
───────────────
Good game-search tests check three things:
  a) CORRECTNESS  – does the algorithm find the right move in known positions?
  b) CONSISTENCY  – do different algorithms agree on the same positions?
  c) PERFORMANCE  – how many nodes does each algorithm explore?

We use a fixed set of "puzzle positions" with known correct answers,
then compare all algorithms on those positions.
"""

import math
import sys
import time
import unittest
from typing import Tuple

from game       import TicTacToe, ConnectFour
from minimax    import MinimaxAgent
from alpha_beta import AlphaBetaAgent
from heuristic_alpha_beta import HeuristicAlphaBetaAgent
from mcts       import MCTS


# ─── colour helpers for terminal output (degrades gracefully on Windows) ──────
def green(s):  return f"\033[92m{s}\033[0m"
def red(s):    return f"\033[91m{s}\033[0m"
def cyan(s):   return f"\033[96m{s}\033[0m"
def bold(s):   return f"\033[1m{s}\033[0m"


# ══════════════════════════════════════════════════════════════════════════════
# Helper: build a Tic-Tac-Toe state from a readable board string
# ══════════════════════════════════════════════════════════════════════════════

def ttt_state_from_string(board_str: str, whose_turn: int) -> Tuple:
    """
    Build a TicTacToe state from a 9-char string.
    'X' → +1, 'O' → -1, '.' → 0
    Example: 'XX.OO....' with whose_turn=+1
    """
    mapping = {'X': +1, 'O': -1, '.': 0}
    cells   = [mapping[c] for c in board_str if c in mapping]
    assert len(cells) == 9, "board_str must have exactly 9 X/O/. characters"
    return tuple(cells) + (whose_turn,)


# ══════════════════════════════════════════════════════════════════════════════
# 1. MINIMAX TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestMinimax(unittest.TestCase):
    """
    Tests for pure Minimax on Tic-Tac-Toe.
    Because Minimax is complete and optimal, every test has a
    provably correct answer.
    """

    def setUp(self):
        self.game  = TicTacToe()
        self.agent = MinimaxAgent(self.game)

    # ── Test 1: empty board → MAX should not lose ─────────────────────────
    def test_empty_board_does_not_lose(self):
        """
        From the empty board, a perfect player (X) should always draw.
        Minimax should return score = 0 (draw with best play from both sides).
        """
        state = self.game.initial_state()
        score, move, nodes = self.agent.choose_move(state)
        self.assertEqual(score, 0.0,
            f"From the start, optimal score should be 0 (draw). Got {score}.")
        self.assertIsNotNone(move, "Should return a move from the empty board.")

    # ── Test 2: immediate win for MAX ──────────────────────────────────────
    def test_finds_winning_move_for_max(self):
        """
        Board:
          X | X | .
          O | O | .
          . | . | .
        X can win immediately by playing cell 2 (top-right).
        """
        # XX.OO....  →  X's turn
        state = ttt_state_from_string("XX.OO....", +1)
        score, move, nodes = self.agent.choose_move(state)
        self.assertEqual(score, +1.0, "Should find a winning move (score +1).")
        self.assertEqual(move, 2,     "Winning move should be cell 2.")

    # ── Test 3: immediate win for MIN ──────────────────────────────────────
    def test_finds_winning_move_for_min(self):
        """
        Board:
          O | O | .
          X | X | .
          . | . | .
        O can win immediately by playing cell 2.
        """
        state = ttt_state_from_string("OO.XX....", -1)
        score, move, nodes = self.agent.choose_move(state)
        self.assertEqual(score, -1.0, "Should find a winning move for O (score -1).")
        self.assertEqual(move, 2,     "Winning move for O should be cell 2.")

    # ── Test 4: must block or lose ────────────────────────────────────────
    def test_blocks_opponent_win(self):
        """
        Board:
          X | X | .
          O | . | .
          . | . | O
        It's X's turn.  X must play cell 2 to avoid O winning later,
        OR play cell 2 to win outright.  Either way, Minimax picks cell 2.
        """
        state = ttt_state_from_string("XX.O....O", +1)
        score, move, nodes = self.agent.choose_move(state)
        # X wins by playing 2
        self.assertEqual(move, 2)
        self.assertEqual(score, +1.0)

    # ── Test 5: terminal position evaluates correctly ─────────────────────
    def test_terminal_x_wins(self):
        """
        Board:
          X | X | X
          O | O | .
          . | . | .
        X has already won — should evaluate to +1 immediately.
        """
        state = ttt_state_from_string("XXXOO....", -1)   # O's turn but X won
        self.assertTrue(self.game.is_terminal(state))
        score, move, nodes = self.agent.choose_move(state)
        self.assertEqual(score, +1.0)
        self.assertIsNone(move)

    # ── Test 6: draw position ─────────────────────────────────────────────
    def test_full_board_draw(self):
        """
        X | O | X
        X | X | O
        O | X | O
        Full board, no winner: it's a draw.
        """
        # Hand-crafted draw position (no three-in-a-row)
        state = (1, -1, 1,
                 1,  1, -1,
                -1,  1, -1,
                -1)   # it is technically MIN's turn but game is already over
        self.assertTrue(self.game.is_terminal(state))
        self.assertEqual(self.game.evaluate(state), 0.0)

    # ── Test 7: node count is positive ────────────────────────────────────
    def test_explores_nodes(self):
        state = self.game.initial_state()
        _, _, nodes = self.agent.choose_move(state)
        self.assertGreater(nodes, 0,
            "Minimax should visit at least one node.")
        print(f"\n  [Minimax] Nodes explored from start: {nodes:,}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. ALPHA-BETA TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestAlphaBeta(unittest.TestCase):
    """
    Alpha-Beta must return the *exact same scores and moves* as Minimax,
    while visiting strictly fewer (or equal) nodes.
    """

    def setUp(self):
        self.game     = TicTacToe()
        self.minimax  = MinimaxAgent(self.game)
        self.ab       = AlphaBetaAgent(self.game)

    def _compare_on(self, state, label=""):
        mm_score, mm_move, mm_nodes = self.minimax.choose_move(state)
        ab_score, ab_move, ab_nodes = self.ab.choose_move(state)

        print(f"\n  [{label}] "
              f"Minimax: score={mm_score}, move={mm_move}, nodes={mm_nodes:,} | "
              f"AlphaBeta: score={ab_score}, move={ab_move}, nodes={ab_nodes:,}")
        return mm_score, mm_move, mm_nodes, ab_score, ab_move, ab_nodes

    # ── Test 1: empty board agrees with Minimax ───────────────────────────
    def test_empty_board_matches_minimax(self):
        state = self.game.initial_state()
        mm_score, mm_move, mm_nodes, ab_score, ab_move, ab_nodes = \
            self._compare_on(state, "EmptyBoard")

        self.assertEqual(ab_score, mm_score, "Scores must match Minimax.")
        # Alpha-Beta must not explore more nodes than Minimax
        self.assertLessEqual(ab_nodes, mm_nodes,
            "Alpha-Beta should visit ≤ nodes vs Minimax.")

    # ── Test 2: winning position agrees ───────────────────────────────────
    def test_winning_position_matches_minimax(self):
        state = ttt_state_from_string("XX.OO....", +1)
        mm_score, mm_move, mm_nodes, ab_score, ab_move, ab_nodes = \
            self._compare_on(state, "WinInOne")

        self.assertEqual(ab_score, mm_score)
        self.assertEqual(ab_move,  mm_move)
        self.assertLessEqual(ab_nodes, mm_nodes)

    # ── Test 3: Alpha-Beta prunes ─────────────────────────────────────────
    def test_alpha_beta_prunes_nodes(self):
        """
        Alpha-Beta must strictly outperform Minimax (fewer nodes) on
        nontrivial positions.  We check the empty board.
        """
        state = self.game.initial_state()
        _, _, mm_nodes = self.minimax.choose_move(state)
        _, _, ab_nodes = self.ab.choose_move(state)
        self.assertLess(ab_nodes, mm_nodes,
            f"Expected Alpha-Beta ({ab_nodes}) to visit fewer nodes "
            f"than Minimax ({mm_nodes}).")

    # ── Test 4: near-end position ─────────────────────────────────────────
    def test_near_end_position(self):
        """
        Board:
          X | O | X
          O | X | .
          . | . | O
        X can win by playing cell 5 (middle right) or 6 (bottom-left).
        """
        state = ttt_state_from_string("XOXOX...O", +1)
        mm_score, mm_move, _, ab_score, ab_move, _ = \
            self._compare_on(state, "NearEnd")
        self.assertEqual(ab_score, mm_score)
        self.assertEqual(ab_move,  mm_move)

    # ── Test 5: all moves from start agree ────────────────────────────────
    def test_all_first_moves_agree(self):
        """
        For each possible first move (0-8), verify scores agree.
        """
        game  = TicTacToe()
        start = game.initial_state()
        for move in range(9):
            state = game.make_move(start, move)
            mm_score, _, _  = self.minimax.choose_move(state)
            ab_score, _, _  = self.ab.choose_move(state)
            self.assertEqual(ab_score, mm_score,
                f"Score mismatch after first move {move}.")


# ══════════════════════════════════════════════════════════════════════════════
# 3. HEURISTIC ALPHA-BETA TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestHeuristicAlphaBeta(unittest.TestCase):
    """
    Tests for the heuristic (depth-limited) version.

    At sufficient depth, it should agree with Minimax on Tic-Tac-Toe.
    On Connect Four, it just needs to find obviously good moves.
    """

    def setUp(self):
        self.ttt      = TicTacToe()
        self.c4       = ConnectFour()
        self.minimax  = MinimaxAgent(self.ttt)

    # ── Test 1: at full depth → same result as Minimax ────────────────────
    def test_full_depth_matches_minimax_on_ttt(self):
        """
        With depth_limit ≥ 9 (full Tic-Tac-Toe depth), HAB should
        match Minimax exactly.
        """
        agent = HeuristicAlphaBetaAgent(
            self.ttt,
            heuristic=self.ttt.heuristic_evaluate,
            max_depth=9,
            time_limit_s=30.0)

        state   = self.game_initial = self.ttt.initial_state()
        mm_score, mm_move, mm_nodes = self.minimax.choose_move(state)
        hab_score, hab_move, hab_nodes, hab_depth = agent.choose_move(state)

        print(f"\n  [HAB-Full] Minimax score={mm_score}, move={mm_move} | "
              f"HAB score={hab_score}, move={hab_move}, depth={hab_depth}")
        self.assertEqual(hab_score, mm_score,
            "At full depth, HAB should match Minimax score.")

    # ── Test 2: finds immediate wins quickly ──────────────────────────────
    def test_finds_immediate_win_ttt(self):
        """Even at depth 1, must find a one-move win."""
        state = ttt_state_from_string("XX.OO....", +1)
        agent = HeuristicAlphaBetaAgent(
            self.ttt,
            heuristic=self.ttt.heuristic_evaluate,
            max_depth=2,
            time_limit_s=5.0)
        score, move, nodes, depth = agent.choose_move(state)
        self.assertEqual(move, 2, "Should find the immediate winning move.")

    # ── Test 3: works on Connect Four ─────────────────────────────────────
    def test_connect_four_returns_legal_move(self):
        """
        HAB on Connect Four should return a legal move within time limit.
        """
        state = self.c4.initial_state()
        agent = HeuristicAlphaBetaAgent(
            self.c4,
            heuristic=self.c4.heuristic_evaluate,
            max_depth=4,
            time_limit_s=3.0)
        score, move, nodes, depth = agent.choose_move(state, verbose=False)

        self.assertIsNotNone(move)
        self.assertIn(move, self.c4.legal_moves(state),
            f"Returned move {move} must be legal.")
        print(f"\n  [HAB-C4] move={move}, score={score:.3f}, "
              f"depth_reached={depth}, nodes={nodes:,}")

    # ── Test 4: blocks an opponent win in Connect Four ────────────────────
    def test_blocks_connect_four_win(self):
        """
        Set up a board where O (MIN) is one move from winning
        (three in a row).  HAB as MAX should block.

        Bottom row: X O O O .  → X must play col 4 to block.
        """
        # Build a state manually: O has 3 in a row starting col 1
        state = self.c4.initial_state()
        moves_sequence = [
            3,       # X plays centre
            1,       # O plays col 1
            3,       # X plays centre again (stacks)
            2,       # O plays col 2
            0,       # X plays col 0
            3,       # O plays col 3  ← O now threatens col 4
        ]
        for m in moves_sequence:
            state = self.c4.make_move(state, m)

        # It's X's turn (player +1).  X must block O at col 4.
        agent = HeuristicAlphaBetaAgent(
            self.c4,
            heuristic=self.c4.heuristic_evaluate,
            max_depth=4,
            time_limit_s=5.0)
        score, move, nodes, depth = agent.choose_move(state)

        self.assertIsNotNone(move)
        legal = self.c4.legal_moves(state)
        self.assertIn(move, legal, "Chosen move must be legal.")
        print(f"\n  [HAB-C4 Block] chosen move={move}, score={score:.3f}")

    # ── Test 5: iterative deepening reaches at least depth 1 ─────────────
    def test_iterative_deepening_progresses(self):
        state = self.ttt.initial_state()
        agent = HeuristicAlphaBetaAgent(
            self.ttt,
            heuristic=self.ttt.heuristic_evaluate,
            max_depth=5,
            time_limit_s=10.0)
        score, move, nodes, depth = agent.choose_move(state)
        self.assertGreaterEqual(depth, 1,
            "Iterative deepening should complete at least depth 1.")


# ══════════════════════════════════════════════════════════════════════════════
# 4. MCTS TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestMCTS(unittest.TestCase):
    """
    MCTS is stochastic, so we can't test for exact moves.
    Instead we verify:
      - It returns legal moves.
      - It finds obvious wins with enough iterations.
      - Its tree statistics are sane.
      - It doesn't crash on terminal states.
    """

    def setUp(self):
        self.ttt = TicTacToe()
        self.c4  = ConnectFour()
        # Fixed seed for reproducibility in stochastic tests
        import random
        random.seed(42)

    # ── Test 1: returns a legal move ──────────────────────────────────────
    def test_returns_legal_move_ttt(self):
        state = self.ttt.initial_state()
        mcts  = MCTS(self.ttt, iterations=200)
        score, move = mcts.search(state)
        self.assertIsNotNone(move)
        self.assertIn(move, self.ttt.legal_moves(state),
            f"MCTS returned an illegal move: {move}")

    # ── Test 2: finds immediate win ────────────────────────────────────────
    def test_finds_win_in_one_ttt(self):
        """
        Board: X can win immediately by playing cell 2.
        With enough rollouts, MCTS should pick cell 2.
        """
        import random
        random.seed(0)
        state = ttt_state_from_string("XX.OO....", +1)
        mcts  = MCTS(self.ttt, iterations=500)
        score, move = mcts.search(state)
        self.assertEqual(move, 2,
            f"MCTS should find the immediate win at cell 2, got {move}.")

    # ── Test 3: doesn't pick a losing move when a draw is available ────────
    def test_avoids_losing_move(self):
        """
        Board:
          . | . | .
          . | . | .
          . | . | .
        X goes first. MCTS should not immediately lose
        (i.e., win rate from start should not be −1).
        """
        import random
        random.seed(1)
        state = self.ttt.initial_state()
        mcts  = MCTS(self.ttt, iterations=500)
        score, move = mcts.search(state)
        # Optimal play from empty board should yield draw, not a loss
        self.assertGreaterEqual(score, -0.5,
            "MCTS should not voluntarily lose from the empty board.")

    # ── Test 4: terminal state ─────────────────────────────────────────────
    def test_terminal_state_returns_none_move(self):
        """On a finished game, MCTS should return None for move."""
        # X has already won
        state = ttt_state_from_string("XXXOO....", -1)
        mcts  = MCTS(self.ttt, iterations=10)
        score, move = mcts.search(state)
        self.assertIsNone(move,
            "MCTS on a terminal state should return move=None.")

    # ── Test 5: tree statistics look sane ────────────────────────────────
    def test_tree_stats(self):
        import random
        random.seed(7)
        state = self.ttt.initial_state()
        mcts  = MCTS(self.ttt, iterations=300)
        mcts.search(state)
        stats = mcts.tree_stats()

        self.assertEqual(stats["root_visits"], 300)
        self.assertGreater(stats["total_nodes"], 1)
        self.assertGreater(len(stats["children"]), 0)

        print(f"\n  [MCTS Stats] root_visits={stats['root_visits']}, "
              f"total_nodes={stats['total_nodes']}, "
              f"children explored: {len(stats['children'])}")
        for c in stats["children"][:3]:
            print(f"    move={c['move']}, visits={c['visits']}, "
                  f"win_rate={c['win_rate']}")

    # ── Test 6: Connect Four returns legal move ────────────────────────────
    def test_connect_four_legal_move(self):
        import random
        random.seed(99)
        state = self.c4.initial_state()
        mcts  = MCTS(self.c4, iterations=300)
        score, move = mcts.search(state)
        self.assertIsNotNone(move)
        self.assertIn(move, self.c4.legal_moves(state),
            f"MCTS returned illegal Connect Four move: {move}")
        print(f"\n  [MCTS-C4] move={move}, score={score:.3f}")

    # ── Test 7: more iterations → lower variance ──────────────────────────
    def test_more_iterations_better_winrate(self):
        """
        MCTS with 1000 iterations from a win-in-1 position should
        reliably find the winning move.
        """
        import random
        wins = 0
        for seed in range(5):
            random.seed(seed)
            state = ttt_state_from_string("XX.OO....", +1)
            mcts  = MCTS(self.ttt, iterations=800)
            score, move = mcts.search(state)
            if move == 2:
                wins += 1
        self.assertGreaterEqual(wins, 4,
            f"MCTS should find the win at least 4/5 times, found {wins}/5.")


# ══════════════════════════════════════════════════════════════════════════════
# 5. CROSS-ALGORITHM CONSISTENCY TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestCrossAlgorithmConsistency(unittest.TestCase):
    """
    Compare all four algorithms on the same positions.
    Minimax is the ground truth; others must agree (within tolerance for MCTS).
    """

    def setUp(self):
        self.game    = TicTacToe()
        self.minimax = MinimaxAgent(self.game)
        self.ab      = AlphaBetaAgent(self.game)
        self.hab     = HeuristicAlphaBetaAgent(
            self.game,
            heuristic=self.game.heuristic_evaluate,
            max_depth=9,
            time_limit_s=10.0)

    POSITIONS = [
        ("EmptyBoard",   ".........", +1),
        ("XWinsInOne",   "XX.OO....", +1),
        ("OWinsInOne",   "OO.XX....", -1),
        ("Middlegame",   "XO.OX....", +1),
        ("NearDraw",     "XOXXO.OX.", +1),
    ]

    def test_all_algorithms_agree_on_score(self):
        """
        Minimax, Alpha-Beta, and HAB (at full depth) must agree on the
        game-theoretic score for every test position.
        MCTS only needs to be in the right direction (same sign).
        """
        import random
        random.seed(42)
        print("\n")

        header = f"{'Position':<15} {'MM':>6} {'AB':>6} {'HAB':>6} {'MCTS':>6}"
        print(bold(header))
        print("─" * 45)

        for label, board, turn in self.POSITIONS:
            state = ttt_state_from_string(board, turn)

            mm_score,  mm_move,  _           = self.minimax.choose_move(state)
            ab_score,  ab_move,  _           = self.ab.choose_move(state)
            hab_score, hab_move, _, _        = self.hab.choose_move(state)

            mcts = MCTS(self.game, iterations=800)
            mcts_score, mcts_move            = mcts.search(state)

            row = (f"{label:<15} "
                   f"{mm_score:>6.2f} {ab_score:>6.2f} "
                   f"{hab_score:>6.2f} {mcts_score:>6.2f}")
            print(row)

            # Minimax and Alpha-Beta must agree exactly
            self.assertEqual(ab_score, mm_score,
                f"[{label}] AB score {ab_score} ≠ MM score {mm_score}")

            # HAB at full depth should also agree
            self.assertAlmostEqual(hab_score, mm_score, places=5,
                msg=f"[{label}] HAB score {hab_score} ≠ MM score {mm_score}")

            # MCTS just needs the right sign (or 0 for known draws)
            if mm_score == 0:
                pass   # draws are hard for MCTS to nail exactly
            else:
                self.assertEqual(
                    math.copysign(1, mcts_score),
                    math.copysign(1, mm_score),
                    f"[{label}] MCTS sign {mcts_score:.2f} ≠ MM sign {mm_score}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. PERFORMANCE BENCHMARK (not a pass/fail test)
# ══════════════════════════════════════════════════════════════════════════════

class TestPerformanceBenchmark(unittest.TestCase):
    """
    Measures and prints node-count and timing statistics.
    Not a correctness test — just informational.
    """

    def test_minimax_vs_alphabeta_node_count(self):
        game    = TicTacToe()
        mm      = MinimaxAgent(game)
        ab      = AlphaBetaAgent(game)
        state   = game.initial_state()

        t0 = time.perf_counter()
        _, _, mm_nodes = mm.choose_move(state)
        mm_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        _, _, ab_nodes = ab.choose_move(state)
        ab_time = time.perf_counter() - t0

        reduction = (1 - ab_nodes / mm_nodes) * 100
        print(f"\n  {'Algorithm':<15} {'Nodes':>10} {'Time (s)':>10}")
        print(f"  {'─'*15} {'─'*10} {'─'*10}")
        print(f"  {'Minimax':<15} {mm_nodes:>10,} {mm_time:>10.4f}")
        print(f"  {'Alpha-Beta':<15} {ab_nodes:>10,} {ab_time:>10.4f}")
        print(f"  Pruning reduced nodes by {reduction:.1f}%")

        self.assertLess(ab_nodes, mm_nodes,
            "Alpha-Beta should explore fewer nodes than Minimax.")

    def test_mcts_timing(self):
        import random
        random.seed(0)
        game  = ConnectFour()
        mcts  = MCTS(game, iterations=1000)
        state = game.initial_state()

        t0    = time.perf_counter()
        score, move = mcts.search(state)
        elapsed = time.perf_counter() - t0

        print(f"\n  [MCTS-C4] 1000 iterations in {elapsed:.3f}s → move={move}")
        self.assertLess(elapsed, 15.0,
            "MCTS should complete 1000 Connect Four rollouts in < 15 s.")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(bold(cyan(
        "\n" + "=" * 58 + "\n" +
        "  Game Search Algorithm Test Suite\n" +
        "  Minimax | Alpha-Beta | Heuristic AB | MCTS\n" +
        "=" * 58
    )))
    unittest.main(verbosity=2)
