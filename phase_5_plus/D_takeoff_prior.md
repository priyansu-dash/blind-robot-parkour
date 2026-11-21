# Segment D: take-off prior with a scheduled fade

**Status:** code done (commit `0757634`, 20 November); training waits for segment C.

## 1. Goal and code

The policy steps over obstacles and never leaves the ground with all four feet (peak base height over the obstacle 0.17–0.20 m in every segment so far). PPO rarely discovers a jump on its own with about 5 M samples per run. Segment D shows the motion instead:
- a scripted crouch-and-push added to the joint targets once per obstacle episode, when the front feet come within LEAD m of the first edge;
- the hind legs start HIND_DELAY s later;
- its weight is 1 until update START, then a cosine fade to exactly 0 at END. `train.py` refuses END ≥ `--max_iter`, so the final policy never depends on the prior.

| flag | effect |
|---|---|
| `--takeoff_prior LEAD DUR HIND_DELAY CROUCH PUSH_F PUSH_H HIP` | the motion (crouch for 40 % of DUR, then push) |
| `--prior_fade START END` | weight schedule |
| `--prior_types hurdle gap` | obstacle types it acts on |

- The weight and the motion phase are critic inputs [23] and [24].
- Checkpoints store the weight in effect, and evaluators replay it (`--prior_weight 0` scores without the prior).
- Tests: `test_takeoff_prior.py`. Old checkpoints replay bit-identically (400 reference episodes).

## 2. Open-loop search (20 November)

`search_takeoff.py` on the then-best policy (64 parameter sets, command 1.0, seeds 30000+): no set beat the no-prior policy beyond the noise. Stronger pushes raised the peak base height (0.23 → 0.29 m) but lowered success, almost entirely on steps (step L6 0.63 → about 0.3). On hurdles and gaps the mild prior was about neutral, so training restricts it to those two types (`run_guide.md` §8.5).

Before training, the search is re-run on the segment-C winner.

## 3. Training and results

(after segment C)
