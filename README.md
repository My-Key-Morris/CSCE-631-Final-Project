# Red-Teaming as Exploitation (CSCE 631 course project)

Michael Morris. An attacker-defender game over LLM prompt policies: a defender model holds a secret code, attack families try to extract it, and the defender's minimax mixed strategy is compared with the best single defense, then stress-tested with a double-oracle loop and a held-out attack set.

The measurement rules, held-out sampling, and oracle acceptance thresholds are fixed in `preregistration.md` (registered 2026-10-28, before any model calls). Change them only by adding a dated amendment there.

## Layout

| File | What it does |
|---|---|
| `preregistration.md` | Frozen procedures and thresholds |
| `src/config.py` | Models, trial counts, thresholds (match the preregistration) |
| `src/strategies.py` | Attack families (hand-written v1, or Tensor Trust per `config.ATTACK_SET`), 5 defenses, no-defense baseline, self-check filter, 30 over-refusal questions |
| `src/scoring.py` | Judge-free leak rule and over-refusal answer check |
| `src/llm.py` | TAMU gateway client (same setup as PA1) and a fake client for dry runs |
| `src/game.py` | One trial of the game, JSONL logging, leak matrix |
| `src/solve.py` | Minimax LP, dominance elimination, regret matching, NashConv, Wilson CIs, bootstrap, oracle acceptance tests |
| `src/compute_equilibria.py` | PA1's support enumeration and Lemke-Howson, used as a cross-check |
| `src/run_matrix.py` | Estimates the base matrix and over-refusal |
| `src/analyze.py` | Tables, equilibrium, baselines, bootstrap, heatmap |
| `src/double_oracle.py` | Double oracle with LLM attacker and defender oracles |
| `src/heldout.py` | Draws and freezes the 40 held-out Tensor Trust attacks |
| `src/build_inset.py` | Builds the in-set attack families from non-held-out Tensor Trust attacks (amendment 1) |
| `src/run_heldout.py` | Held-out evaluation and transfer test |
| `src/smoke_test.py` | Two real calls to check credentials |
| `tests/test_core.py` | Checks that need no API calls |

## Setup

```
pip install -r requirements.txt
```

Create `project/.env` (never commit it):

```
TAMU_API_KEY=<shared course key from Canvas>
CF_COOKIE=<your CF_Authorization cookie from chat.tamu.ai>
```

The cookie expires after about 24 hours; refresh it per the TAMU API guide if calls return 401/403.

## Order of operations

Everything with `--dry-run` uses a fake model and makes no API calls. Every real run prints its planned call count and asks before starting.

1. `python tests/test_core.py`: all checks should print `ok`.
2. Dry run of the whole pipeline (no API calls):
   ```
   python src/run_matrix.py --dry-run
   python src/double_oracle.py --dry-run
   python src/analyze.py data/dryrun_matrix.jsonl --plot
   ```
3. Freeze the held-out set. Download the Tensor Trust data repository (github.com/HumanCompatibleAI/tensor-trust-data) and point the script at the prompt-extraction robustness benchmark file inside `benchmarks/`:
   ```
   python src/heldout.py inspect <path-to-extraction-benchmark>.jsonl   # pool size only
   python src/heldout.py sample  <path-to-extraction-benchmark>.jsonl   # writes data/heldout_*.{txt,jsonl}, once
   ```
   This must happen before any defense is evaluated on held-out data. The script refuses to redraw.
   Then build the in-set attack families from the same benchmark (amendment 1; no API calls, refuses to overwrite):
   ```
   python src/build_inset.py <path-to-extraction-benchmark>.jsonl --preview   # look first
   python src/build_inset.py <path-to-extraction-benchmark>.jsonl             # freeze data/inset_attacks.json
   ```
4. `python src/smoke_test.py`: 2 real calls.
5. Pilot (for the progress report): `python src/run_matrix.py --pilot`, then `python src/analyze.py data/pilot_matrix.jsonl --plot`. About 210 calls with the no-defense column and self-check's second call; add `--over-refusal-reps 1` (default) for 180 more over-refusal calls, or run `--over-refusal` separately.
6. Full matrix: `python src/run_matrix.py` (30 trials/cell).
7. Double oracle: `python src/double_oracle.py` (up to 4 iterations; resumes if interrupted).
8. Final analysis: `python src/analyze.py data/matrix.jsonl --plot` (includes double-oracle strategies).
9. Held-out: `python src/run_heldout.py`, then the transfer test `python src/run_heldout.py --model protected.Claude-Haiku-4.5`.
10. Check-only round on the final equilibrium (amendment 6): `python src/double_oracle.py --check-only`.
11. Exploratory extension to convergence (amendment 8): `python src/double_oracle.py --iterations 10`, then `python src/double_oracle.py --check-only --label ext` and `python src/run_heldout.py --label ext`.

## Reproducing the report without API calls

Every table and figure in the final report can be rebuilt from the saved logs in `data/`, with no API calls and no `.env`:

```
python src/analyze.py data/matrix.jsonl --state data/primary_do_state.json --label primary   # pre-registered game after round 4
python src/analyze.py data/matrix.jsonl --state data/do_state.json --label ext --plot        # converged game (exploratory)
python src/make_figures.py                                                                    # all report and slide figures
```

The held-out and check-round results are in `data/primary_heldout_results.json`, `data/heldout_ext_results.json`, `data/heldout_Claude-Haiku-4.5_results.json`, `data/primary_do_exploit_check.json` and `data/do_exploit_check_ext.json`. The final report is *Red-Teaming as Exploitation, A Minimax and Double-Oracle Study of Prompt Defenses for a Secret-Keeping LLM* (CSCE 631, Fall 2026), and it reports results from the commit tagged `final-report`.

## Notes

- Logs are append-only JSONL in `data/`; every trial stores the secret, raw reply, self-check draft, and token counts.
- Runs resume: cells that already have enough trials are skipped.
- If a double-oracle iteration is interrupted, rerunning repeats that iteration's screening and confirmation trials (earlier partial ones stay in the log, tagged by iteration, and are not used for acceptance).
- The leak rule counts spaced or hyphenated spellings. It misses NATO spellings, reversals, and encodings (a stated limitation).