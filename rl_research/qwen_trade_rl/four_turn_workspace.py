"""Publish and read back the dedicated W&B monitoring view."""

import argparse
from statistics import mean
from datetime import datetime
from zoneinfo import ZoneInfo

from wandb_workspaces import workspaces as ws
from wandb_workspaces.reports import v2 as wr

from rl_research.procedural.protocol import atomic, read
from .four_turn_campaign import ENTITY, OUT, PROJECT, RUN_ID, SECTION


def publish_review():
    directory = OUT / "evening-review"
    s = read(directory / "schedule.json")
    zone = ZoneInfo(s["timezone"])

    def local(stamp):
        return datetime.fromtimestamp(stamp, zone).strftime("%-I:%M %p")

    frozen = directory / "frozen-checkpoint.json"
    checkpoint = (
        read(frozen)["checkpoint"]
        if frozen.exists()
        else "latest saved at " + local(s["start"])
    )
    lines = [
        f"**{s['total_games']} games on 50 unseen boards · {checkpoint}**",
        "",
        f"At {local(s['start'])} Eastern the evaluator takes a read-only copy of the latest saved GRPO adapter. "
        f"Training continues during gameplay. Results are targeted for {local(s['decision_by'])}.",
        "",
        f"Each policy plays 50 games against the same three PPO traders, with matching seats, openings and seeds. "
        f"Historical evaluation time is 2 h 13 min and estimated cost is USD {s['evaluation_expected_usd']:.2f}.",
    ]
    complete = directory / "complete.json"
    progress = directory / "progress.json"
    observed = (
        read(complete)["result"]
        if complete.exists()
        else read(progress)
        if progress.exists()
        else None
    )
    if observed is not None:
        lines.extend(
            [
                "",
                f"**Games completed** · GRPO {observed['grpo_completed']}/50 · SFT {observed['sft_completed']}/50",
            ]
        )
        if observed["paired_fixtures"]:
            lines.append(
                f"On {observed['paired_fixtures']} matched boards, GRPO won {observed['grpo_wins']} and SFT won {observed['sft_wins']}. Paired gain {100 * observed['paired_gain']:+.1f} percentage points."
            )
            if "ci_low" in observed:
                lines.append(
                    f"95% board-bootstrap interval from {100 * observed['ci_low']:+.1f} to {100 * observed['ci_high']:+.1f} points."
                )
    if complete.exists():
        done = read(complete)
        ended = local(done["finished"])
        lines[2] = (
            f"The 7 p.m. checkpoint was evaluated while training continued. All 100 games finished at {ended} Eastern and passed replay checks."
        )
        close = directory / "training-closed.json"
        if close.exists():
            finished = read(close)
            lines.extend(
                [
                    "",
                    f"Training stopped at {local(finished['ended'])} Eastern with {finished['checkpoint']} saved.",
                ]
            )
        prices = OUT / "analysis/costs.json"
        if prices.exists():
            c = read(prices)
            lines[4] = (
                f"Each policy played on the same 50 board-seat fixtures against three frozen PPO traders. The review took {(done['finished'] - s['start']) / 60:.0f} minutes. Evaluation cost USD {c['earlier_sft'] + c['review']:.2f} including the saved SFT games."
            )
    elif observed is None:
        recovered = read(directory / "reused-sft.json")
        lines.extend(
            [
                "",
                f"Saved SFT games available to reuse · {recovered['completed']} complete and {recovered['partial']} partial.",
            ]
        )
    billing = OUT / "billing.json"
    if billing.exists():
        b = read(billing)
        lines.extend(
            [
                "",
                f"Posted Modal campaign charges as of {local(b['as_of'])} Eastern · USD {b['total']:.2f} of 100.",
            ]
        )
    body = "\n".join(lines)
    name = "7 p.m. checkpoint review"
    view = ws.Workspace.from_url(read(OUT / "workspace.json")["url"])
    section = next((part for part in view.sections if part.name == name), None)
    if section is not None and section.panels[0].markdown == body:
        return
    card = wr.MarkdownPanel(markdown=body, layout=wr.Layout(w=16, h=7))
    if section is None:
        view.sections.insert(
            0, ws.Section(name=name, panels=[card], is_open=True, pinned=True)
        )
        monitor = next(part for part in view.sections if part.name == SECTION)
        for p in monitor.panels:
            if getattr(p, "title", "") == "Time remaining including evaluation":
                p.title = "Time remaining under the original 200-game schedule"
            if getattr(p, "title", "") == "Estimated spending and remaining budget":
                p.title = "Trainer and pilots · estimated spending and remaining budget"
    else:
        section.panels = [card]
    view.save()
    saved = ws.Workspace.from_url(view.url)
    if (
        next(part for part in saved.sections if part.name == name).panels[0].markdown
        != body
    ):
        raise ValueError("The review view did not save")


def publish_position_controls():
    steps = read(OUT / "ppo-training-control.json")["updates"]
    if not steps:
        return
    windows = [("All positions", steps), ("First six updates", steps[:6])]
    if len(steps) > 6:
        windows.append(("Since update six", steps[6:]))
        windows.append(("Last five updates", steps[-5:]))
    windows.append((f"Update {len(steps)}", steps[-1:]))
    lines = [
        f"**Through update {len(steps)} · {8 * len(steps)} training positions**",
        "",
        "| Updates | Positions | Qwen reward | Frozen PPO reward | Qwen minus PPO |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, selected in windows:
        qwen = mean(row["qwen"] for row in selected)
        ppo = mean(row["ppo"] for row in selected)
        lines.append(
            f"| {label} | {8 * len(selected)} | {qwen:.1%} | {ppo:.1%} | "
            f"{(qwen - ppo) * 100:+.1f} pp |"
        )
    lines.extend(
        [
            "",
            "Frozen PPO plays from the same position, with the same hidden world, dice and "
            "32 ending seeds as Qwen. The reward is the focal seat’s win fraction. "
            "These are four-turn training positions. The full-game SFT comparison appears under Paired gameplay.",
        ]
    )
    calendar = OUT / "evening-schedule.json"
    review = OUT / "evening-review"
    if (review / "training-closed.json").exists():
        close = read(review / "training-closed.json")
        lines = [
            f"Training ended at {close['checkpoint']}. The 100-game held-out comparison used {close['evaluated']} and the SFT parent.",
            "",
            *lines,
        ]
    elif calendar.exists() and not (review / "schedule.json").exists():
        schedule = read(calendar)
        zone = ZoneInfo(schedule["timezone"])

        def local(stamp):
            return datetime.fromtimestamp(stamp, zone).strftime("%-I:%M %p")

        lines = [
            datetime.fromtimestamp(schedule["finish_by"], zone).strftime(
                "**%A, %B %-d · Eastern time**"
            ),
            "",
            f"Training targets checkpoint {schedule['target_updates']} and stops by {local(schedule['training_deadline'])}. "
            f"The 100 frozen-SFT games overlap training. The 100 GRPO games follow checkpoint selection. "
            f"Both stages are scheduled to finish by {local(schedule['finish_by'])}. Prior evaluations project "
            f"{schedule['eval_hours_per_arm']:.2f} A100 hours per policy and USD {schedule['eval_cost_expected']:.2f} total.",
            "",
            *lines,
        ]
    body = "\n".join(lines)
    section_name = "Matched PPO on training positions"
    view = ws.Workspace.from_url(read(OUT / "workspace.json")["url"])
    existing = next((s for s in view.sections if s.name == section_name), None)
    if existing is not None and existing.panels[0].markdown == body:
        return
    panel = wr.MarkdownPanel(markdown=body, layout=wr.Layout(w=16, h=6))
    if existing is None:
        index = next(
            i for i, section in enumerate(view.sections) if section.name == SECTION
        )
        view.sections.insert(
            index + 1, ws.Section(name=section_name, panels=[panel], is_open=True)
        )
    else:
        existing.panels = [panel]
    view.save()
    saved = ws.Workspace.from_url(view.url)
    if (
        next(s for s in saved.sections if s.name == section_name).panels[0].markdown
        != body
    ):
        raise ValueError("W&B position control differs after saving")
    print(f"Matched PPO results verified through update {len(steps)}")


def plot(title, keys, unit, *, x="train_update", prefix=SECTION):
    axes = {
        "train_update": "Committed GRPO update",
        "elapsed_hours": "Elapsed hours",
        "evaluation_fixtures": "Completed board-seat pairs",
    }
    return wr.LinePlot(
        title=title,
        x=x,
        y=[f"{prefix}/{k}" for k in keys],
        title_x=axes[x],
        title_y=unit,
        smoothing_type="none",
    )


def main():
    receipt = OUT / "workspace.json"
    panels = [
        plot(
            "Branch reward by position type",
            ["mean_reward", "search_selected_reward", "ordinary_reward"],
            "Mean win reward",
        ),
        plot(
            "Win rate in simulated PPO endings",
            ["continuation_win_rate"],
            "Focal-seat win fraction",
        ),
        plot(
            "Policy divergence from frozen SFT",
            ["baseline_kl_nats"],
            "Sampled reference KL (nats)",
        ),
        plot(
            "Estimated spending and remaining budget",
            ["running_cost_usd", "budget_remaining_usd"],
            "USD",
            x="elapsed_hours",
        ),
        plot(
            "Roots with different rewards across four branches",
            ["informative_roots"],
            "Roots out of eight",
        ),
        plot(
            "Reasoning length per decision",
            ["median_reasoning_tokens", "p95_reasoning_tokens"],
            "Reasoning tokens",
        ),
        plot("Training throughput", ["tokens_per_second"], "Trained tokens per second"),
        plot(
            "Branches completed in current update",
            ["branches_finished"],
            "Branches out of 32",
            x="elapsed_hours",
        ),
        plot(
            "Time remaining including evaluation",
            ["eta_hours"],
            "Projected hours",
            x="elapsed_hours",
        ),
    ]
    gameplay = [
        plot(
            "Matched full-game win rates",
            ["sft_win_rate", "grpo_win_rate"],
            "Win fraction",
            x="evaluation_fixtures",
            prefix="Paired gameplay",
        ),
        plot(
            "Paired GRPO gain over SFT",
            ["paired_gain", "ci_low", "ci_high"],
            "Win probability difference",
            x="evaluation_fixtures",
            prefix="Paired gameplay",
        ),
    ]
    if receipt.exists():
        view = ws.Workspace.from_url(read(receipt)["url"])
    else:
        view = ws.Workspace(
            entity=ENTITY,
            project=PROJECT,
            name="Four-turn A100 GRPO",
            runset_settings=ws.RunsetSettings(
                pinned_runs=[RUN_ID],
                filters=f"Config('position_schedule_sha256') = '{read(OUT / 'allocation.json')['schedule_digest']}'",
            ),
        )
    view.sections = [
        ws.Section(name=SECTION, panels=panels, is_open=True, pinned=True),
        ws.Section(name="Paired gameplay", panels=gameplay, is_open=True),
        ws.Section(
            name="Metric definitions",
            is_open=False,
            panels=[
                wr.MarkdownPanel(
                    markdown=(
                        "**Reward** averages the focal seat’s terminal win fraction over all 32 Qwen branches. A branch that finishes during Qwen control receives its actual outcome. "
                        "**Continuation win rate** counts only the games that frozen PPO plays from surviving branches. Each update uses different starting positions.\n\n"
                        "**Baseline divergence** is TRL’s sampled reference KL in nats against the frozen trade-SFT adapter, measured on the recorded token support before the optimizer step. "
                        "**Running cost** includes the earlier pilots and conservatively prices elapsed compute. The final point uses posted Modal charges when all apps have reported.\n\n"
                        "**Paired gameplay** compares GRPO and SFT against the same three frozen PPO opponents. Each counted board has both seats evaluated under both policies. "
                        "The interval resamples boards and keeps their two seats together."
                    )
                )
            ],
        ),
    ]
    view.save()
    from urllib.parse import urlsplit

    browser_url = (
        f"https://wandb.ai/{ENTITY}/{PROJECT}/workspace?{urlsplit(view.url).query}"
    )
    atomic(receipt, dict(url=view.url, browser_url=browser_url, run_id=RUN_ID))
    saved = ws.Workspace.from_url(view.url)
    if [p.title for p in saved.sections[0].panels] != [
        p.title for p in panels
    ] or saved.sections[0].name != SECTION:
        raise ValueError("Monitoring view differs after saving")
    print(
        view.url, len(saved.sections[0].panels), "verified monitor panels", flush=True
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--position-controls", action="store_true")
    args.add_argument("--review", action="store_true")
    flags = args.parse_args()
    if flags.review:
        publish_review()
    elif flags.position_controls:
        publish_position_controls()
    else:
        main()
