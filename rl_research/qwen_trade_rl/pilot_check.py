"""Check replay, four-seat rewards, and move-ranking agreement across independent seeds."""

from concurrent.futures import ProcessPoolExecutor

from .positions import RUN, game, panel, read, restore, rows, terminal_scores, atomic


def check_root(row):
    match, menu = restore(row)
    seat = match.seat
    first = panel.digest(match.prompt(menu))
    if match.direct_role:

        def trade(menu_id):
            option = match.options[menu_id]
            if option.kind in ("accept", "pass", "decline"):
                return {"action_id": menu_id, "trade_action": {"action": option.kind}}

        opts = [d for idx in menu if (d := trade(idx))]
    else:
        opts = [{"action_id": i} for i in range(min(2, len(menu)))]
    if not opts:
        raise ValueError("No applicable move")
    choices = {str(idx): opt for idx, opt in enumerate(opts[:2])}
    x = terminal_scores(row, choices, 16, "pilot-rank-a")
    repeated = terminal_scores(row, choices, 16, "pilot-rank-a")
    y = terminal_scores(row, choices, 16, "pilot-rank-b")
    assert x == repeated and first == panel.digest(match.prompt(menu))
    for outcomes in (*x.values(), *y.values()):
        assert len(outcomes) == 16 and all(i in (-1, 0, 1, 2, 3) for i in outcomes)
        assert sum(outcomes.count(i) for i in range(4)) == 16 - outcomes.count(-1)

    def gap(record):
        return (
            (record["1"].count(seat) - record["0"].count(seat)) / 16
            if len(choices) == 2
            else None
        )

    return {
        "seat": seat,
        "role": row[1]["role"],
        "root": first,
        "choices": choices,
        "a": x,
        "b": y,
        "gap_a": gap(x),
        "gap_b": gap(y),
    }


if __name__ == "__main__":
    candidates = rows(read(RUN / "positions.json"), "pilot")
    chosen = [
        next(r for r in candidates if r[0]["seat"] == seat and r[1]["role"] == "board")
        for seat in range(4)
    ]
    chosen += [
        next(r for r in candidates if r[1]["role"] == role)
        for role in ("reply", "offer", "confirm")
    ]
    chosen += [r for r in candidates if r[1]["role"] == "board" and r not in chosen][:5]
    with ProcessPoolExecutor(4, initializer=game.initialize) as pool:
        results = list(pool.map(check_root, chosen))
    valid = [v for v in results if v["gap_a"] is not None]
    strict = [v for v in valid if v["gap_a"] * v["gap_b"] != 0]
    atomic(
        RUN / "pilot-replay-check.json",
        {
            "roots": results,
            "comparisons": len(valid),
            "strict_comparisons": len(strict),
            "same_strict_rank": sum(v["gap_a"] * v["gap_b"] > 0 for v in strict),
        },
    )
