"""Recover intermediate BC checkpoints and score them on the original monitoring panel."""

from unittest.mock import patch

from . import cloning, common, monitor
from .common import OUT, Fleet, atomic, checkpoint, read, sha
from .game import Model, torch
from torch.optim.optimizer import register_optimizer_step_post_hook


def recover(target):
    bc = read(OUT / "bc.json")
    labels = bc["labels"]
    packs = sorted((OUT / "teacher").glob("*.npz"))
    assert len(packs) == len(list((OUT / "teacher").glob("*.json")))
    assert sum(read(p.with_suffix(".json"))["labels"] for p in packs) == labels
    # Run the archived fitting procedure in isolation; the loader only needs the original packs.
    target.mkdir(exist_ok=True, parents=True)
    model_state = Model().state_dict()
    names = list(model_state)
    epochs = 4
    steps_per_epoch = bc["steps"] // epochs
    steps = 0

    def capture(optimizer, args, kwargs):
        nonlocal steps
        steps += 1
        if steps % steps_per_epoch == 0:
            parameters = optimizer.param_groups[0]["params"]
            checkpoint(
                target / f"epoch-{steps // steps_per_epoch}.pt",
                {name: p.detach() for name, p in zip(names, parameters, strict=True)},
            )

    # The historical run seeded torch before spawning its collectors; preserve that order.
    atomic(target / "pilot.json", read(OUT / "pilot.json"))
    with (
        patch.object(common, "OUT", target),
        patch.object(cloning, "OUT", target),
        patch.object(cloning, "collect", return_value=(packs, labels)),
        register_optimizer_step_post_hook(capture),
    ):
        cloning.main()
    assert sha(bc["path"]) == bc["sha256"]
    original = torch.load(bc["path"], weights_only=True)
    last = torch.load(target / "epoch-4.pt", weights_only=True)
    assert original.keys() == last.keys() and all(
        torch.equal(last[k], v) for k, v in original.items()
    ), "BC replay differs from original"
    atomic(
        target / "verified-replay.json",
        dict(
            original_sha256=bc["sha256"],
            epochs=epochs,
            steps=bc["steps"],
            labels_per_epoch=labels,
            epoch_files={str(i): sha(target / f"epoch-{i}.pt") for i in range(1, 5)},
        ),
    )


def main():
    target = OUT / "labeled-charts" / "bc-replay"
    if not (target / "verified-replay.json").exists():
        recover(target)
    receipt = read(target / "verified-replay.json")
    # Use the same evaluator with a separate output directory for this retrospective chart.
    atomic(target / "layouts.json", read(OUT / "monitor" / "layouts.json"))
    fleet = Fleet()
    try:
        with patch.object(monitor, "DIR", target), patch.object(monitor, "log"):
            for epoch in (1, 2, 3):
                path = target / f"epoch-{epoch}.pt"
                assert sha(path) == receipt["epoch_files"][str(epoch)]
                monitor.evaluate(
                    fleet,
                    dict(
                        stage="bc-epoch",
                        minute=epoch,
                        path=str(path),
                        sha256=sha(path),
                        epoch=epoch,
                        teacher_examples=epoch * receipt["labels_per_epoch"],
                    ),
                )
    finally:
        fleet.pool.close()
        fleet.pool.join()


if __name__ == "__main__":
    main()
