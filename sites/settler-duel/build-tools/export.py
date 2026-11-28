"""Export the verified procedural self-play actor and its two-player BASE board schema."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE.parent / "dist/game"
RUN = ROOT / "rl_research/results/selfplay-mac-60pct-20261119T1435Z"
sys.path.insert(0, str(ROOT))
from backend.catan_server import CatanBridge
from catanatron.models import map as maps
from rl_research.bc_dagger_stage1 import core
from rl_research.t4_backend import backend, layout

def reference_game(catan_map):
    return core.Game([core.Player(c) for c in core.COLORS], seed=40, catan_map=catan_map)

def checkpoint():
    path = RUN / "selfplay-final.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = json.loads((RUN / "training-complete.json").read_text())
    assert digest == receipt["sha256"] == json.loads((RUN / "verification.json").read_text())["endpoint_sha256"]
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["kind"] == "selfplay" and state["version"] == receipt["iteration"]
    core.validate_contract(state["contract"])
    model = core.Model().eval()
    model.load_state_dict(state["model"])
    return model, digest, receipt

def export(compiler):
    OUT.mkdir(parents=True, exist_ok=True)
    model, digest, receipt = checkpoint()
    with (OUT / "selfplay-1900.f32").open("wb") as f:
        for layer in (model.body[0], model.body[2], model.policy):
            for tensor in (layer.weight, layer.bias):
                f.write(tensor.detach().numpy().astype("<f4").tobytes())

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "game.cpp"
        src.write_text(backend.source() + "\n" + (HERE / "browser.cpp").read_text())
        subprocess.run([compiler, "c++", "-target", "wasm32-freestanding", "-std=c++17",
                        "-O3", "-ffp-contract=off", "-nostdlib", "-fno-exceptions", "-fno-rtti",
                        "-c", str(src), "-o", str(src.with_suffix(".o"))], check=True)
        subprocess.run([compiler, "wasm-ld", "--no-entry", "--export-dynamic", "--export-memory",
                        "--allow-undefined", "--strip-all", str(src.with_suffix(".o")),
                        "-o", str(OUT / "rules.wasm")], check=True)

    island = core.Game([core.Player(c) for c in core.COLORS], seed=40).state.board.map
    game = reference_game(island)
    board, initial = layout.board_array(game), layout.state_array(game)
    (OUT / "base.bin").write_bytes(board.tobytes() + initial.tobytes())
    geo = CatanBridge.board_data(SimpleNamespace(game=game))
    tiles = sorted(geo["tiles"], key=lambda tile: tile["id"])
    ports = [sorted(p.nodes[n] for n in maps.PORT_DIRECTION_TO_NODEREFS[p.direction])
             for _, p in sorted(island.ports_by_id.items())]
    resource_id = {r: i for i, r in enumerate(layout.R)}
    spiral = [island.tiles[c].id for c in maps.spiral_land_coordinates(island.tiles, (2, -2, 0))]
    feature = core.FEATURE_NAMES.index
    board_encoding = dict(
        terrainBag=[resource_id.get(r, -1) for r in maps.BASE_MAP_TEMPLATE.tile_resources],
        portBag=[resource_id.get(r, 5) for r in maps.BASE_MAP_TEMPLATE.port_resources],
        spiral=spiral, spiralNumbers=maps.BASE_NUMBERS_IN_SPIRAL_ORDER,
        probabilities=[maps.number_probability(n) for n in range(13)],
        terrainFeatures=[[feature(f"TILE{t}_IS_{r}") for r in [*layout.R, "DESERT"]] for t in range(19)],
        portFeatures=[[feature(f"PORT{p}_IS_{r}") for r in [*layout.R, "THREE_TO_ONE"]] for p in range(9)],
        robberFeatures=[feature(f"TILE{t}_HAS_ROBBER") for t in range(19)],
        probabilityFeatures=[feature(f"TILE{t}_PROBA") for t in range(19)],
        diceFeatures=[feature(f"exact_tile_{t}_dice_0") for t in range(19)])
    assert all(feature(f"exact_tile_{t}_dice_{n}") == board_encoding["diceFeatures"][t] + n
               for t in range(19) for n in range(13))
    metadata = dict(iteration=receipt["iteration"], transitions=receipt["transitions"],
                    checkpointSha256=digest, boardBytes=layout.BOARD.itemsize, stateBytes=layout.STATE.itemsize,
                    boardFields={n: f[1] for n, f in layout.BOARD.fields.items()},
                    stateFields={n: f[1] for n, f in layout.STATE.fields.items()},
                    nodes=[[n["x"], n["y"]] for n in geo["nodes"]], edges=layout.EDGES, ports=ports,
                    tiles=[[t["x"], t["y"], t["nodes"]] for t in tiles], generator=board_encoding)
    (OUT / "model.json").write_text(json.dumps(metadata, separators=(",", ":")))
    print(f"Exported self-play {receipt['iteration']}; SHA-256 {digest}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", default="zig")
    export(parser.parse_args().zig)
