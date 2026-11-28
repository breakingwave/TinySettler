"""Reconstruct generated islands in Catanatron and compare complete games with the self-play actor."""
import hashlib
import json
import subprocess

import torch
from export import HERE, checkpoint, layout, maps, reference_game
from rl_research.t4_backend.backend import Backend, Batch


def main():
    torch.set_num_threads(1)
    model, _, _ = checkpoint()
    backend = Backend("cpu")
    report = json.loads(subprocess.check_output(["node", str(HERE / "replay.mjs")]))
    decisions = 0
    for game in report["games"]:
        tiles = maps.initialize_tiles(
            maps.BASE_MAP_TEMPLATE,
            shuffled_tile_resources_param=[layout.R[r] if r >= 0 else None for r in reversed(game["layout"]["terrain"])],
            shuffled_port_resources_param=[layout.R[r] if r < 5 else None for r in reversed(game["layout"]["harbors"])],
        )
        ref = reference_game(maps.CatanMap.from_tiles(tiles))
        board = layout.board_array(ref)
        assert hashlib.sha256(board.tobytes()).hexdigest() == game["board"], "board encoding differs"
        initial = layout.state_array(ref)
        initial["deck"] = game["deck"]
        batch = Batch(backend, [board], [initial])
        for row in game["moves"]:
            state = batch.snapshot()[0]
            assert (state["vp"] + state["dev"][:, 4]).max() < 10
            seat = int(state["actor"])
            obs = batch.obs([0], [seat])
            assert row["obs"] == hashlib.sha256(obs.tobytes()).hexdigest()
            ids = batch.masks()[0].nonzero()[0]
            assert row["legal"] == ids.tolist()
            with torch.inference_mode():
                logits, _ = model(torch.from_numpy(obs))
            assert row["choice"] == ids[logits[0, ids].argmax().item()]
            batch.step([row["choice"]], [row["outcome"]])
            decisions += 1
        final = batch.snapshot()[0]
        assert int((final["vp"] + final["dev"][:, 4]).argmax()) == game["winner"]
        assert (final["vp"] + final["dev"][:, 4]).max() >= 10
    print(f"{report['distinctLayouts']} distinct generated layouts, {len(report['games'])} games, "
          f"{decisions} exact observation, legal-action and policy-choice matches")


if __name__ == "__main__":
    main()
