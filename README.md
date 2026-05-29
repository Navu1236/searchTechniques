# Game Search Algorithms

A clean, well-documented implementation of four classic **adversarial game-search** algorithms, each building on the last.

```
Minimax  →  Alpha-Beta  →  Heuristic Alpha-Beta  →  MCTS
 (exact)      (faster)        (scales up)          (no heuristic needed)
```

---

## Algorithms

### 1. Minimax (`minimax.py`)
The foundational algorithm.  Explores the **entire** game tree and returns the game-theoretically optimal move, assuming both players play perfectly.

- **Players**: MAX (tries to maximise score) and MIN (tries to minimise score).
- **Complexity**: O(b^d) time, O(b·d) space.
- **Best for**: Small, solved games like Tic-Tac-Toe.

### 2. Alpha-Beta Pruning (`alpha_beta.py`)
Minimax with a smarter search order.  Maintains a window `[α, β]` and **skips entire subtrees** that cannot influence the final decision.

- **Returns the identical answer** as Minimax.
- **Best case complexity**: O(b^(d/2)) — roughly doubles search depth for free.
- **Key insight**: A move that's "too good" for one player proves the current branch is irrelevant.

### 3. Heuristic Alpha-Beta (`heuristic_alpha_beta.py`)
Depth-limited Alpha-Beta with:
- A **heuristic evaluation function** called at the horizon instead of exploring to game end.
- **Iterative deepening**: completes depth 1, then 2, then 3… so there's always a best answer ready.
- **Move ordering**: cheaply sorts moves by the heuristic before searching — maximises pruning.
- **Time budget**: stops cleanly when time runs out.

### 4. Monte-Carlo Tree Search (`mcts.py`)
A fundamentally different approach — no hand-crafted heuristic needed.

| Phase | What happens |
|-------|-------------|
| **Selection** | Walk down the tree using UCB1 to balance exploration vs exploitation |
| **Expansion** | Add one unexplored child to the selected node |
| **Simulation** | Play a random game to completion ("rollout") |
| **Backpropagation** | Update win/visit counts all the way back to the root |

After all iterations, pick the child with the **most visits** (most reliable estimate).

---

## File Structure

```
search-techniques-2/
├── game.py                  ← Abstract Game interface + TicTacToe + ConnectFour
├── minimax.py               ← Pure Minimax
├── alpha_beta.py            ← Alpha-Beta Pruning
├── heuristic_alpha_beta.py  ← Depth-limited + Iterative Deepening AB
├── mcts.py                  ← Monte-Carlo Tree Search with UCB1
├── test_algorithms.py       ← Full test suite (unittest)
├── demo.py                  ← Interactive demonstrations
└── README.md                ← This file
```

---

## Running

```bash
# Run all tests
python test_algorithms.py

# Run tests with pytest (more detailed output)
python -m pytest test_algorithms.py -v

# Watch all algorithms in action
python demo.py
```

---

## Tests Covered

| Test Class | What's verified |
|------------|----------------|
| `TestMinimax` | Empty board, win-in-1 (X and O), blocking moves, terminal states, draw detection |
| `TestAlphaBeta` | Exact agreement with Minimax on all positions; proves pruning reduces node count |
| `TestHeuristicAlphaBeta` | Full-depth match with Minimax; immediate wins; Connect Four legality; blocking |
| `TestMCTS` | Legal moves; win-in-1 detection; avoids losing moves; tree stats sanity; timing |
| `TestCrossAlgorithmConsistency` | All four algorithms on same positions — tabulated side-by-side comparison |
| `TestPerformanceBenchmark` | Node counts + timing: Minimax vs Alpha-Beta; MCTS timing on Connect Four |

---

## Quick Example

```python
from game       import TicTacToe
from alpha_beta import AlphaBetaAgent

game  = TicTacToe()
agent = AlphaBetaAgent(game)
state = game.initial_state()

score, move, nodes = agent.choose_move(state)
print(f"Best move: {move}, Score: {score}, Nodes visited: {nodes}")
```

---

## Algorithm Comparison

| Property | Minimax | Alpha-Beta | Heuristic AB | MCTS |
|----------|---------|------------|-------------|------|
| Exact answer | ✅ | ✅ | ✗ (approx) | ✗ (stochastic) |
| Scales to large games | ✗ | ✗ | ✅ | ✅ |
| Needs heuristic | ✗ | ✗ | ✅ | ✗ |
| Anytime (any-time budget) | ✗ | ✗ | ✅ | ✅ |
| Handles huge branching | ✗ | ✗ | With limits | ✅ |

---

## Design Principles

- **Separation of concerns**: Game rules live in `game.py`; algorithms are completely independent.
- **Non-destructive states**: `make_move()` always returns a *new* state — no mutation bugs.
- **Pluggable heuristics**: Pass any `callable(state) → float` to `HeuristicAlphaBetaAgent`.
- **Consistent interface**: All agents expose `choose_move(state)` returning `(score, move, ...)`.
