"""Score board choices with the live four-seat trading rules in the continuation."""
from . import trade_game as game
from .llm_game import TOOLS, ROLLOUT_CAP, greedy, native, np, torch
from .llm_trade import OPEN_TRADE_GUIDE, PrivateBoardEvaluator

VERSION = "ppo-trading-board-preview-v1"
GUIDE = OPEN_TRADE_GUIDE.replace(
    "Board planning tools simulate board moves only.",
    "Both board planning tools simulate domestic offers, replies and confirmations using the frozen PPO trading policies.",
)
BOARD_TOOLS = [
    dict(tool, description=tool["description"] + " All four simulated seats can trade using the frozen PPO trade head, including your seat.")
    for tool in TOOLS
]


class TradeBoardEvaluator(PrivateBoardEvaluator):
    def __init__(self, match, menu):
        super().__init__(match, menu)
        if not match.table.open_resources or match.table.trade_head is None:
            raise ValueError("Trade-aware planning needs the live open-resource game and frozen trade head")

    @torch.inference_mode()
    def evaluate(self, first, targets, horizon):
        values, leaves = [], []
        reached = [0] * len(targets)
        capped = offers = completed = 0
        cutoff = int(self.match.state["turns"]) + horizon
        for seed in self.seeds:
            branch = self.match.table.fork(self.root, seed)
            state = branch.state
            done = 0
            for ply in range(ROLLOUT_CAP + 1):
                win = branch.winner()
                if win >= 0:
                    values.append(float(win == self.root))
                    break
                branch.open_window()
                while branch.window is not None:
                    actions, gains = branch.window.menu(branch.board, state)
                    chosen = actions[branch.trade_choice(actions, gains)]
                    branch.choose(chosen)
                    offers += chosen.kind == "offer"
                    completed += chosen.kind == "confirm"
                mine = state["actor"] == self.root
                if mine and ply > 0 and state["turns"] >= cutoff:
                    leaves.append(native.obs(branch.board, state))
                    break
                if ply == ROLLOUT_CAP:
                    capped += 1
                    break
                legal = np.flatnonzero(native.mask_at(branch.board, state))
                if ply == 0 and first >= 0:
                    action = int(self.menu[first])
                    done += int(bool(targets and action in targets[0]))
                else:
                    if mine and done < len(targets):
                        eligible = [a for a in legal if a in targets[done]]
                        if eligible:
                            legal = np.asarray(eligible)
                            done += 1
                        elif game.l.END in legal:
                            legal = np.array([game.l.END])
                    action = int(legal[0]) if len(legal) == 1 else greedy(self.match.net, branch.board, state, legal)
                branch.apply_board(action)
            for i in range(done):
                reached[i] += 1
        if leaves:
            _, logits = self.match.net(torch.from_numpy(np.stack(leaves)))
            values.extend(logits.sigmoid().tolist())
        return dict(estimated_value=round(float(np.mean(values)), 4) if values else None,
                    worlds=len(self.seeds), scored_worlds=len(values), reached_each_goal=reached,
                    ply_cap_hits=capped, simulated_offers=offers, simulated_completed_trades=completed)
