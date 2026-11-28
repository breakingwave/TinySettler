from .common import *
from rl_research.procedural.protocol import writer
from torch.nn.functional import cross_entropy, binary_cross_entropy_with_logits


def collect(fleet, count):
    directory = OUT / "teacher"
    directory.mkdir(exist_ok=True)
    index = done = truncated = labels = 0
    paths = []
    while done < count:
        path = directory / f"{done:06d}.npz"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            meta = read(receipt)
            assert path.exists() and meta["first"] == index
        else:
            need = min(32, count - done)
            group = []
            first = index
            failed = 0
            while len(group) < need:
                jobs = [
                    ("bc", j, j % 4, 2, "bc", None)
                    for j in range(index, index + need - len(group))
                ]
                rows = fleet.run(jobs)
                index += len(rows)
                group.extend(r for r in rows if r["winner"] >= 0)
                failed += sum(r["winner"] < 0 for r in rows)
            meta = dict(
                first=first,
                index=index,
                completed=len(group),
                truncated=failed,
                labels=pack(group, path),
            )
            atomic(receipt, meta)
        index = meta["index"]
        done += meta["completed"]
        truncated += meta["truncated"]
        labels += meta["labels"]
        paths.append(path)
        if done % 512 == 0 or done == count:
            log(
                "teacher",
                games=done,
                truncated=truncated,
                labels=labels,
                cpu=fleet.stats(),
            )
    return paths, labels


def main():
    lock = writer(OUT / "cloning.lock")
    if (OUT / "bc.json").exists():
        return
    plan = read(OUT / "pilot.json")
    f.torch.manual_seed(724)
    fleet = Fleet()
    paths, labels = collect(fleet, plan["bc_games"])
    fleet.pool.close()
    fleet.pool.join()
    f.torch.set_num_threads(8)
    model = f.Model()
    opt = f.torch.optim.AdamW(model.parameters(), lr=0.0004)
    rng = np.random.default_rng(725)
    updates = 0
    for epoch in range(4):
        correct = total = 0
        for i in rng.permutation(len(paths)):
            with np.load(paths[i]) as block:
                x = f.torch.from_numpy(block["x"].astype(np.float32))
                mask = f.torch.from_numpy(
                    np.unpackbits(block["mask"], axis=1, count=f.ACTIONS).astype(bool)
                )
                actions = f.torch.from_numpy(block["a"].astype(np.int64))
                wins = f.torch.from_numpy(block["y"].astype(np.float32))
            for idx in np.array_split(rng.permutation(len(x)), max(1, len(x) // 384)):
                logits, v = model(x[idx])
                logits = logits.masked_fill(~mask[idx], -1e9)
                loss = cross_entropy(
                    logits, actions[idx]
                ) + 0.25 * binary_cross_entropy_with_logits(v, wins[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                f.torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                updates += 1
                correct += (logits.argmax(1) == actions[idx]).sum().item()
                total += len(idx)
        log(
            "bc-fit",
            epoch=epoch + 1,
            labels=labels,
            training_accuracy=correct / total,
            steps=updates,
        )
    path = save_model(model, "bc.pt")
    atomic(
        OUT / "bc.json",
        dict(
            path=path,
            sha256=sha(path),
            labels=labels,
            games=plan["bc_games"],
            steps=updates,
        ),
    )


if __name__ == "__main__":
    main()
