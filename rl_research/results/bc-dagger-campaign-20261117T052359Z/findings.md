# Campaign stopped for Mac continuation

All VPS work was stopped at the user’s request. No task-owned CPU supervisor/observer or allocated T4 remains. See `STOPPED.json`, `MAC_RESUME.md` and `mac-evaluation-file-manifest.json`.

All five BC fits and both matched A/B continuation rounds finished. Each branch has latest full optimizer state at30,000 updates and a selected24,000-update policy. Round2 used514 accepted games (zero rejected), with486 original jobs intentionally unattempted. B’s training set is9,000 BC +1,514 DAgger games; development remains1,000 original BC games.

| Selected policy | D2 fixed-panel wins | Fresh D1 status |
|---|---:|---|
| Common BC parent |117/256|111/256 complete:58wins,53losses,0errors/truncations|
| Continued BC A |114/256|Not started:0/256|
| DAgger B |110/256|Not started:0/256|

A/B D2 results are validated reuse of byte-identical selected policies on the same frozen panel. They add zero independent games; original receipts and cost provenance are preserved. There are657 fresh D1 games remaining. Partial parent D1 outcomes are not a completed strength estimate. Final scaling analysis remains pending.

Latest30k development excess CE: A0.4263157, B0.4197865; selected24k CE: A0.4191891, B0.4159288. Latest value BCE: A0.88203/B0.82518, worse than the original-development VP baseline (~0.53208). These are teacher-continuation diagnostics, not calibrated learner win probabilities or learned-value planning evidence.

Final T4 usage:3.651422 allocated hours, approximately4.199136 compute units, including retries/setup/transfers/recovery checks. All owned runtimes stopped. Currency/VPS tariffs were not supplied. Actual post-runtime W&B artifact restoration, selected/latest Adam preservation, CPU export parity and repeated CPU next-step recovery passed for both rounds. See `round-2-server-recovery-probe.json` and `round-2-checkpoint-completion-audit.json`.

VPS CPU performance degraded; a15-second read-only sample observed70.33% guest CPU steal with zero cgroup throttling. Host cause was not resolved, and no infrastructure changes or extra paid CPU services were made. Mac performance and numerical compatibility remain unmeasured.

Frozen working campaign source:bulk/source-campaign-v3; cached-cost analysis reference:bulk/source-analysis-v4. Additional workspace future-replication edits were stopped unfinished. Preserve them, but do not run them as the primary continuation. No production collection, PPO, search/self-play, simulator rewrite, final10,000-game benchmark or followup campaign was launched.

Earlier intermediate narrative is preserved in `findings.before-user-stop.md`. All raw BC/DAgger metrics, source snapshots, per-game receipts, W&B identities and checkpoint recovery sets remain intact.
