# Repository guidelines

This branch contains the Unitree G1 + Dex1 StoreCups training and closed-loop evaluation workflows. See
`README.md` for the two entry points. Use Python 3.12 and run lightweight commands from this repository root.

Use the pinned IsaacLab-Arena checkout and image documented in `examples/g1_storecups_arena/README.md`.
Do not modify upstream simulator code. Extend behavior from this project and send unavoidable fixes upstream.
Keep Omniverse, Isaac Lab, Torch and OpenPI imports behind runtime functions so CLI and config validation work
without simulator or model dependencies.

New Python and YAML files require an Apache-2.0 SPDX header. Use four-space Python indentation, type annotations,
snake_case functions/modules, PascalCase classes, and a 120-character Black limit. Add focused `test_*.py` coverage;
run `uv run pytest tests/unit tests/contract` before simulator tests.

Do not commit official HDF5, parquet datasets, checkpoints, USD assets, videos, hidden manifests, or run outputs to
normal Git history. Commit immutable URI, revision, license, and SHA-256 metadata instead. Never replace an explicit
`TBD` with an invented release value.

## Multi-agent coordination

- Handle straightforward questions and small, tightly coupled changes directly. Use multiple subagents when a complex
  task has independent work that can proceed in parallel with a clear handoff.
- The lead agent owns the plan, scope, dependencies, integration, and final verification. Delegate implementation and
  execution of independent work to subagents. Give each a concrete deliverable, an exclusive set of files or resources
  to change, and an acceptance check. Assign one owner to each shared resource, such as a GPU or output directory.
- Agree on paths, schemas, and other handoff details before work starts. Start independent work immediately, schedule
  dependent work around explicit handoffs, and keep the user informed of progress and blockers that affect delivery.
- Review and integrate the returned work, verify the combined result through its normal entry point, and resolve
  failures before reporting completion. State any remaining gaps and what was verified.

## Language preference

Think in English. When the user writes in Chinese, respond in concise Chinese.
