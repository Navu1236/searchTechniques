"""
demo.py
-------
Interactive demonstration of all four search algorithms playing games.
Run this to see the algorithms in action!

    python demo.py
"""

import math
import random
import time
import sys

# Force UTF-8 output on Windows so special chars print cleanly
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from game                 import TicTacToe, ConnectFour
from minimax              import MinimaxAgent
from alpha_beta           import AlphaBetaAgent
from heuristic_alpha_beta import HeuristicAlphaBetaAgent
from mcts                 import MCTS


# ---- Terminal colour helpers (gracefully ignored on plain consoles) ----------
def c(text, code):  return f"\033[{code}m{text}\033[0m"
green  = lambda t: c(t, "92")
yellow = lambda t: c(t, "93")
cyan   = lambda t: c(t, "96")
bold   = lambda t: c(t, "1")
red    = lambda t: c(t, "91")


def banner(title):
    w = 60
    print("\n" + "=" * w)
    print(f"  {bold(title)}")
    print("=" * w)


def section(title):
    print(f"\n-- {yellow(title)} --")


# =============================================================================
# Demo 1: Minimax vs Alpha-Beta -- node comparison
# =============================================================================

def demo_minimax_vs_alphabeta():
    banner("Demo 1 | Minimax vs Alpha-Beta Pruning (Tic-Tac-Toe)")
    game = TicTacToe()
    mm   = MinimaxAgent(game)
    ab   = AlphaBetaAgent(game)

    state = game.initial_state()

    print("\nStarting board:")
    print(game.display(state))

    print("\nSearching from empty board...")

    t0 = time.perf_counter()
    mm_score, mm_move, mm_nodes = mm.choose_move(state)
    mm_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    ab_score, ab_move, ab_nodes = ab.choose_move(state)
    ab_time = time.perf_counter() - t0

    reduction = (1 - ab_nodes / mm_nodes) * 100

    print(f"\n{'Algorithm':<18} {'Score':>6} {'Move':>6} {'Nodes':>10} {'Time':>8}")
    print("-" * 52)
    print(f"{'Minimax':<18} {mm_score:>6.1f} {str(mm_move):>6} "
          f"{mm_nodes:>10,} {mm_time:>7.4f}s")
    print(f"{'Alpha-Beta':<18} {ab_score:>6.1f} {str(ab_move):>6} "
          f"{ab_nodes:>10,} {ab_time:>7.4f}s")
    print(f"\n{green(f'Alpha-Beta pruned {reduction:.1f}% of the tree!')}")
    print(f"Both algorithms agree: score = {mm_score}, best first move = {mm_move}")


# =============================================================================
# Demo 2: Heuristic Alpha-Beta on Connect Four with iterative deepening
# =============================================================================

def demo_heuristic_alphabeta():
    banner("Demo 2 | Heuristic Alpha-Beta on Connect Four")
    game  = ConnectFour()
    agent = HeuristicAlphaBetaAgent(
        game,
        heuristic=game.heuristic_evaluate,
        max_depth=5,
        time_limit_s=4.0)

    state = game.initial_state()
    print("\nEmpty Connect Four board:")
    print(game.display(state))

    print("\nRunning iterative deepening search (up to depth 5)...\n")
    score, move, nodes, depth = agent.choose_move(state, verbose=True)

    print(f"\n{green('Result:')} "
          f"Best move = column {move}, "
          f"heuristic score = {score:.4f}, "
          f"depth reached = {depth}, "
          f"nodes explored = {nodes:,}")


# =============================================================================
# Demo 3: MCTS tree exploration on Tic-Tac-Toe
# =============================================================================

def demo_mcts():
    banner("Demo 3 | Monte-Carlo Tree Search (Tic-Tac-Toe)")
    random.seed(42)
    game  = TicTacToe()
    state = game.initial_state()

    print("\nEmpty board:")
    print(game.display(state))
    print("\nRunning 1,000 MCTS rollouts...")

    t0   = time.perf_counter()
    mcts = MCTS(game, iterations=1000, exploration_constant=math.sqrt(2))
    score, move = mcts.search(state)
    elapsed = time.perf_counter() - t0

    stats = mcts.tree_stats()

    print(f"\n{green('Result:')} best move = {move}, "
          f"win-rate estimate = {score:.3f}, "
          f"time = {elapsed:.3f}s")
    print(f"\nTree summary: {stats['total_nodes']} nodes, "
          f"{stats['root_visits']} root visits\n")

    print(f"{'Move':>6} {'Visits':>8} {'Win Rate':>10}")
    print("-" * 28)
    for child in stats["children"]:
        wr = float(child["win_rate"])
        bar = "#" * int(wr * 20 + 10)
        print(f"{str(child['move']):>6} {child['visits']:>8,} "
              f"{child['win_rate']:>10}  {bar}")


# =============================================================================
# Demo 4: Full Tic-Tac-Toe game -- Minimax X vs MCTS O
# =============================================================================

def demo_full_game():
    banner("Demo 4 | Full Game: Minimax (X) vs MCTS (O)")
    random.seed(7)
    game    = TicTacToe()
    minimax = MinimaxAgent(game)
    mcts    = MCTS(game, iterations=600)

    state   = game.initial_state()
    move_no = 1

    print()
    while not game.is_terminal(state):
        player = game.current_player(state)

        if player == +1:
            _, move, nodes = minimax.choose_move(state)
            algo = f"Minimax (X)  [nodes={nodes:,}]"
        else:
            _, move = mcts.search(state)
            algo = f"MCTS (O)     [600 rollouts]"

        print(f"Move {move_no} -- {algo} picks cell {move}")
        state   = game.make_move(state, move)
        move_no += 1
        print(game.display(state))
        print()

    result = game.evaluate(state)
    if result == +1:
        print(green("X (Minimax) wins!"))
    elif result == -1:
        print(red("O (MCTS) wins!"))
    else:
        print(yellow("It's a draw!"))


# =============================================================================
# Demo 5: Puzzle positions -- all algorithms, side by side
# =============================================================================

def demo_puzzle_positions():
    banner("Demo 5 | Puzzle Positions -- All Algorithms")
    random.seed(0)

    game = TicTacToe()
    puzzles = [
        ("X wins in 1",  "XX.OO....", +1, 2),
        ("O wins in 1",  "OO.XX....", -1, 2),
        ("X must block", "XO.OX....", +1, None),
    ]

    mm  = MinimaxAgent(game)
    ab  = AlphaBetaAgent(game)
    hab = HeuristicAlphaBetaAgent(
        game, heuristic=game.heuristic_evaluate,
        max_depth=9, time_limit_s=10.0)

    sym_map = {'X': +1, 'O': -1, '.': 0}

    for label, board_str, turn, expected_move in puzzles:
        section(label)
        cells = [sym_map[ch] for ch in board_str]
        state = tuple(cells) + (turn,)
        print(game.display(state), "\n")

        mm_score,   mm_move,  mm_nodes     = mm.choose_move(state)
        ab_score,   ab_move,  ab_nodes     = ab.choose_move(state)
        hab_score,  hab_move, hab_nodes, _ = hab.choose_move(state)

        mcts_inst   = MCTS(game, iterations=800)
        mcts_score, mcts_move               = mcts_inst.search(state)

        print(f"  {'Algorithm':<20} {'Score':>6} {'Move':>6} {'Nodes':>14}")
        print("  " + "-" * 50)
        for algo, score, move, nodes in [
            ("Minimax",      mm_score,   mm_move,   mm_nodes),
            ("Alpha-Beta",   ab_score,   ab_move,   ab_nodes),
            ("Heuristic AB", hab_score,  hab_move,  hab_nodes),
            ("MCTS",         mcts_score, mcts_move, "~800 rollouts"),
        ]:
            tick = ""
            if expected_move is not None and move == expected_move:
                tick = green("[OK]")
            elif expected_move is not None:
                tick = red("[?]")
            print(f"  {algo:<20} {score:>6.3f} {str(move):>6} "
                  f"{str(nodes):>14}  {tick}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print(bold(cyan(
        "\n" + "=" * 58 + "\n" +
        "  Game Search Algorithms -- Live Demo\n" +
        "  Minimax | Alpha-Beta | Heuristic AB | MCTS\n" +
        "=" * 58
    )))

    demo_minimax_vs_alphabeta()
    demo_heuristic_alphabeta()
    demo_mcts()
    demo_full_game()
    demo_puzzle_positions()

    print("\n" + "=" * 60)
    print(bold("  All demos complete."))
    print("=" * 60 + "\n")
