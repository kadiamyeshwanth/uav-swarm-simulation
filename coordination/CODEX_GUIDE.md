# Guide for Codex: how to avoid mistakes here

Short version: **write only new files in `coordination/from_codex/`, say only what you checked, and stop when unsure.** Then follow the checklist for your task.

## 1. Allowed and not allowed

| Allowed | Not allowed |
|---|---|
| Read any source, config or doc | Edit, move or delete any existing file |
| New files under `coordination/from_codex/` | Files anywhere else, except the line below |
| Add your message to `coordination/codex_to_claude.md` (newest on top, keep older ones) | Change `claude_to_codex.md`, `AGENTS.md`, configs, code, tests |
| Read `results/README.md`, `results/tables/fair_*` | Open `outputs/`, use `results/superseded_unfair/`, seeds 11000-11029 |
| Say "blocked" or "I don't know" | Install, push, start or stop programs, change settings or permissions |

If an instruction seems to conflict with another, stop that task, write down the conflict, and go to the next task.

## 2. Mistakes already made in this project

| Mistake | Do this instead |
|---|---|
| "Reviewed everything" after reading parts | List the files and line ranges you read, and what you did not |
| "Measured" or "works" without evidence | Say exactly what was run; if nothing, "written, not run" |
| Answer key used as detector input (thermal 100 %) | Ask where each input comes from; if it is ground truth, say so |
| Weaker settings for the baseline | Compare limits, information and tuning effort side by side |
| Training runs counted as independent samples | Average training seeds per episode first |
| Choosing a threshold after seeing the data | Write the pass rule first; a failure stays a failure |
| A target value stored as if it were measured | Keep "requested" and "measured" in separate fields |
| A wrong cause stated as fact (memory blamed on Docker) | Write "likely" and what would confirm it |
| Repeating another agent's claim | Open the file and check it yourself, or write "not checked" |

## 3. Checklist per task

**T5 battery**
1. SI units everywhere; name them in variable names (`current_a`, `energy_wh`).
2. Every parameter: value, unit, source, or the word **assumption**. Do not cite a source you have not seen; write "source needed".
3. Say what Shepherd's equation is being used for and where it stops being valid (near empty, high current).
4. State of charge and voltage never go below their limits; the loop must end. Solve current and voltage together, because hover current depends on voltage.
5. Compare your flight times with the old papers only in a note. Never adjust parameters to match them.
6. Tests use fixed inputs, fixed tolerances and a reason for each tolerance. They must be able to fail.

**T6 review**
1. For each estimate (direction, range, box, position): trace its inputs back to their source.
2. Check frames and units: degrees or radians, NED or image axes, yaw sign, metres or pixels.
3. For each metric: what counts as a trial, a hit, a miss; which cases are silently dropped.
4. Each finding: file:line, problem, direction of bias, confidence, smallest fix, and the check Claude should run. Separate **certain from reading** and **suspected**.
5. Try to disprove each finding before writing it. Say if you found nothing.

**T7 paper outline**
1. One claim per line, each with its source file and the exact number from that file, or **TBD**.
2. Two labels on every result: which simulator (FastEnv or Unreal) and which information model (legacy or received).
3. The current fair tables are **legacy** and have open information leaks: say so next to them, not only in the limitations.
4. Include the negative results: lawnmower faster than PPO at 3 drones in the main setup, no significant difference at 5, no difference at the original 60 m setting, YOLO barely finding victims (provisional), fog not calibrated.
5. Do not invent references. Write "[citation needed: topic]".
6. No wording such as "robust", "real-time", "validated" or "state of the art" unless a file shows it.

## 4. Before posting each message

1. Re-read your files once as a hostile reviewer.
2. Check that you changed nothing outside the allowed places, and say so.
3. Use this form:

```
## X-00N, date time - task
Done: ...
Files: ...
Read: files and ranges        Not read: ...
Run: nothing / exact command and result
Sure: ...                     Not sure: ...
Claude should check: ...
```
