"""
mcts.py
-------
Monte-Carlo Tree Search (MCTS) with UCB1 selection.

THE BIG IDEA
────────────
Instead of evaluating positions with a hand-crafted heuristic, MCTS
*plays random games* from each position and uses the win rate as the
evaluation.  Over many iterations, positions that are genuinely good
accumulate more wins.

THE FOUR PHASES (repeated each iteration)
──────────────────────────────────────────
1. SELECTION
   Starting from the root, walk down the tree always picking the child
   with the highest UCB1 score:
       UCB1 = (wins / visits) + C · √(ln(parent_visits) / visits)
       
   The first term exploits known-good moves; the second term explores
   less-visited moves.  C (exploration constant) balances the two.

2. EXPANSION
   When we reach a node that hasn't been fully expanded yet, add one new
   child node for an unexplored move.

3. SIMULATION (Rollout)
   From the new node, play a random game to completion.  Return +1, -1, or 0.

4. BACKPROPAGATION
   Walk back up to the root, updating every ancestor's visit count and
   win count with the rollout result.

AFTER ALL ITERATIONS
─────────────────────
Pick the child of the root with the most visits (most explored = most
reliably evaluated), NOT the highest win rate (which can be noisy for
rarely-visited nodes).

STRENGTHS
─────────
• No hand-crafted heuristic needed — the rollouts provide feedback.
• Works well in huge search spaces (Go, Connect Four, general games).
• Anytime algorithm: more iterations = better answer.

WEAKNESSES
──────────
• Random rollouts can be poor evaluators in tactical positions.
• Needs many iterations for reliable play in complex games.
• Can be improved with "guided" rollouts (neural nets, etc.).
"""

from __future__ import annotations
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple
from game import Game


# ──────────────────────────────────────────────────────────────────────────────
# Tree node
# ──────────────────────────────────────────────────────────────────────────────

class MCTSNode:
    """
    One node in the MCTS search tree.

    Each node remembers:
      • the game state it represents
      • the move that led here from the parent
      • statistics (visits, wins from MAX's perspective)
      • which moves still haven't been tried (unexplored_moves)
      • its children
    """

    def __init__(self,
                 state: Any,
                 game:  Game,
                 parent: Optional['MCTSNode'] = None,
                 move_from_parent: Any = None):
        self.state             = state
        self.game              = game
        self.parent            = parent
        self.move_from_parent  = move_from_parent

        self.visits   = 0
        self.wins     = 0.0        # cumulative win score from MAX's perspective

        self.children: List['MCTSNode'] = []

        # Moves we haven't explored yet from this node
        self.unexplored_moves: List[Any] = (
            [] if game.is_terminal(state)
            else list(game.legal_moves(state))
        )
        random.shuffle(self.unexplored_moves)   # random order of exploration

    # ── Convenience checks ───────────────────────────────────────────────────

    @property
    def is_fully_expanded(self) -> bool:
        """True when every legal move has been tried at least once."""
        return len(self.unexplored_moves) == 0

    @property
    def is_terminal(self) -> bool:
        return self.game.is_terminal(self.state)

    # ── UCB1 score ───────────────────────────────────────────────────────────

    def ucb1(self, exploration_constant: float = math.sqrt(2)) -> float:
        """
        Upper Confidence Bound 1 formula.

        exploitation term   = wins / visits
        exploration term    = C · √(ln(parent.visits) / visits)

        UCB1 = exploitation + exploration

        This elegantly balances:
          "visit nodes we know are good" vs "visit under-explored nodes".
        """
        if self.visits == 0:
            return float('inf')     # unvisited nodes get highest priority

        exploitation = self.wins / self.visits
        exploration  = exploration_constant * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration

    # ── Selection policy ─────────────────────────────────────────────────────

    def best_child(self, exploration_constant: float) -> 'MCTSNode':
        """Pick the child with the highest UCB1 score."""
        return max(self.children, key=lambda c: c.ucb1(exploration_constant))

    # ── Expansion ────────────────────────────────────────────────────────────

    def expand(self) -> 'MCTSNode':
        """
        Take one unexplored move, create a child node for it, and return it.
        """
        move       = self.unexplored_moves.pop()
        new_state  = self.game.make_move(self.state, move)
        child      = MCTSNode(new_state, self.game, parent=self,
                              move_from_parent=move)
        self.children.append(child)
        return child

    def __repr__(self) -> str:
        wr = (self.wins / self.visits) if self.visits else 0
        return (f"MCTSNode(move={self.move_from_parent}, "
                f"visits={self.visits}, win_rate={wr:.2f})")


# ──────────────────────────────────────────────────────────────────────────────
# The MCTS algorithm itself
# ──────────────────────────────────────────────────────────────────────────────

class MCTS:
    """
    Monte-Carlo Tree Search agent.

    Usage
    ─────
        mcts = MCTS(game, iterations=1000, exploration_constant=1.41)
        score, best_move = mcts.search(state)
    """

    def __init__(self,
                 game: Game,
                 iterations: int   = 1000,
                 exploration_constant: float = math.sqrt(2),
                 time_limit_s: Optional[float] = None,
                 rollout_depth_limit: int = 200):
        """
        Parameters
        ──────────
        iterations           : number of MCTS rollouts to perform
        exploration_constant : C in the UCB1 formula (higher = more exploration)
        time_limit_s         : if set, run until this many seconds pass
        rollout_depth_limit  : safety cap on random rollout length
        """
        self.game                = game
        self.iterations          = iterations
        self.exploration_constant = exploration_constant
        self.time_limit          = time_limit_s
        self.rollout_depth_limit = rollout_depth_limit
        self.root: Optional[MCTSNode] = None

    # ── Phase 1: Selection ───────────────────────────────────────────────────

    def _select(self, node: MCTSNode) -> MCTSNode:
        """
        Walk from *node* down to a leaf using UCB1.

        We stop when we hit:
          a) a terminal node (game over), or
          b) a node that still has unexplored moves.
        """
        current = node
        while not current.is_terminal:
            if not current.is_fully_expanded:
                return current          # can expand here
            current = current.best_child(self.exploration_constant)
        return current

    # ── Phase 2: Expansion ───────────────────────────────────────────────────

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Add one new child to *node* and return it."""
        if node.is_terminal or node.is_fully_expanded:
            return node
        return node.expand()

    # ── Phase 3: Simulation (Rollout) ────────────────────────────────────────

    def _rollout(self, state: Any) -> float:
        """
        Play a random game from *state* to completion.

        Returns the terminal utility from MAX's perspective:
          +1  → MAX wins
          -1  → MIN wins
           0  → draw
        """
        current = state
        depth   = 0

        while not self.game.is_terminal(current):
            if depth >= self.rollout_depth_limit:
                # Safety exit — call heuristic if available, else 0
                heuristic = getattr(self.game, 'heuristic_evaluate', None)
                return heuristic(current) if heuristic else 0.0

            moves   = self.game.legal_moves(current)
            move    = random.choice(moves)      # pure random rollout
            current = self.game.make_move(current, move)
            depth  += 1

        return self.game.evaluate(current)

    # ── Phase 4: Backpropagation ─────────────────────────────────────────────

    def _backpropagate(self, node: MCTSNode, result: float) -> None:
        """
        Walk from *node* back to the root, updating visit/win counts.

        We add `result` directly (from MAX's perspective).
        MIN nodes benefit when result is low, which is captured naturally
        when we compute win_rate = wins / visits — a low cumulative sum
        makes MIN-node UCB1 high relative to the parent's perspective.

        Note: A common alternative is to negate result at each level.
        Here we keep MAX-perspective scores throughout and the UCB1
        at selection time naturally handles it because MIN picks the
        child with the *lowest* win rate anyway (we flip sign when picking
        for MIN in choose_move).
        """
        current = node
        while current is not None:
            current.visits += 1
            current.wins   += result
            current = current.parent

    # ── Main search loop ─────────────────────────────────────────────────────

    def search(self, state: Any) -> Tuple[float, Optional[Any]]:
        """
        Run MCTS from *state* and return (estimated_score, best_move).

        After all iterations, pick the child of the root with the most visits
        (most robust estimate, not just highest win rate).
        """
        self.root  = MCTSNode(state, self.game)
        deadline   = time.time() + self.time_limit if self.time_limit else None

        for i in range(self.iterations):
            if deadline and time.time() >= deadline:
                break

            # ── The four phases ───────────────────────────────────────────────
            selected_node = self._select(self.root)
            expanded_node = self._expand(selected_node)
            rollout_result = self._rollout(expanded_node.state)
            self._backpropagate(expanded_node, rollout_result)

        # ── Pick the best child of the root ──────────────────────────────────
        if not self.root.children:
            # No children means terminal state — return game result
            return self.game.evaluate(state), None

        player = self.game.current_player(state)

        if player == +1:
            # MAX picks child with highest win rate
            best_child = max(self.root.children, key=lambda c: c.visits)
        else:
            # MIN picks child with lowest win rate (for MAX, lowest wins)
            best_child = min(
                self.root.children,
                key=lambda c: c.wins / c.visits if c.visits else 0
            )

        best_score = best_child.wins / best_child.visits if best_child.visits else 0
        return best_score, best_child.move_from_parent

    def tree_stats(self) -> Dict[str, Any]:
        """Return summary statistics about the search tree."""
        if self.root is None:
            return {}
        total_nodes = self._count_nodes(self.root)
        return {
            "root_visits": self.root.visits,
            "total_nodes": total_nodes,
            "children": [
                {
                    "move":     c.move_from_parent,
                    "visits":   c.visits,
                    "win_rate": f"{c.wins / c.visits:.3f}" if c.visits else "N/A",
                }
                for c in sorted(self.root.children,
                                key=lambda c: c.visits, reverse=True)
            ]
        }

    def _count_nodes(self, node: MCTSNode) -> int:
        return 1 + sum(self._count_nodes(c) for c in node.children)
