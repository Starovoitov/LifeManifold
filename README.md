# LifeManifold

**Explore cellular-automata “worlds” as points in rule space** — simulate them, search diverse high-quality niches with MAP-Elites, optionally guide generation with an LLM + surrogate, and inspect archives in a Streamlit UI.

Core loop: `WorldSpec` (rules + parameters) → `run_world` → behavioral metrics → archive or metrics JSONL.

Requires **Python ≥ 3.11** and [`uv`](https://docs.astral.sh/uv/), or Docker (the path below). The shell launchers in `scripts/` are bash, and `make install` builds a Linux virtualenv.

## Install

```bash
make install                 # creates .venv and syncs dependencies
source .venv/bin/activate    # optional; or prefix commands with uv run
```

Dashboard extras are included in `make install`. To sync only the dashboard group later: `make install-dashboard`.

## Quickstart (MAP-Elites)

Primary path — illuminate a behavior archive from a scheduler YAML:

```bash
uv run python -m worldspace --illuminator mapelites \
  --scheduler worldspace/specs/map_elites_scheduler_mini.yaml \
  --output-dir artifacts/map_elites_smoke \
  --seed 42 --steps 200 --grid 8
```

Writes `artifacts/map_elites_smoke/map_elites_archive.jsonl`. Same smoke as CI:

```bash
make smoke-map-elites
```

## Run experiments in Docker

Use this on Windows, or anywhere the bash launchers should run in Linux. Docker Desktop has to be running. The first run builds `lifemanifold-experiment` from `uv.lock`, including the CUDA PyTorch wheel, so the image is several GB. That environment is copied once into a Docker volume mounted at `/workspace/.venv`. The repo itself is bind-mounted at `/workspace`, so archives and logs stay in this tree, and the `.venv` on the host is left alone. A `.env` in the repo root is loaded when the file exists.

From PowerShell:

```powershell
.\scripts\docker-experiment.ps1 scripts/run_cvt_baseline.sh
.\scripts\docker-experiment.ps1 uv run python -m worldspace --illuminator mapelites --scheduler worldspace/specs/map_elites_scheduler_mini.yaml --output-dir artifacts/map_elites_smoke --seed 42 --steps 200 --grid 8
.\scripts\docker-experiment.ps1 -Gpu uv run python scripts/train_surrogate.py
.\scripts\docker-experiment.ps1
```

A path that ends in `.sh` is passed to `bash`. No arguments opens a shell in the container. `-Gpu` adds [`docker-compose.gpu.yml`](docker-compose.gpu.yml) and needs an NVIDIA GPU visible to Docker Desktop. Every other run stays on CPU.

From a Unix shell the same service is:

```bash
docker compose run --rm experiment bash scripts/run_cvt_baseline.sh
docker compose run --rm -it experiment bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm experiment uv run python scripts/train_surrogate.py
```

## Dashboard

```bash
streamlit run dashboard/Home.py
```

Default scan picks up the smoke archive above. Paths and discovery: `dashboard/config/config.yaml` — see [docs/DASHBOARD.md](docs/DASHBOARD.md).

## Batch exploration (legacy)

Generate and simulate a fixed set of worlds (PCA / k-means layout, not the MAP-Elites archive):

```bash
uv run python -m worldspace \
  --generator random \
  --worlds 30 \
  --steps 200 \
  --grid 40 \
  --metrics-trace results/metrics.jsonl
```

## DeepSeek selector follow-up: API probe

The probe renders the NAS and Binary requests offline by default. With
`DEEPSEEK_API_KEY` set in the environment, `--live` sends one request per
selected task, without retries. It reports latency, model/mode checks,
available token counts, and schema status without printing credentials
or completions.

```bash
python3 scripts/probe_deepseek_selector.py
python3 scripts/probe_deepseek_selector.py --live --task nas
python3 scripts/probe_deepseek_selector.py --live --task binary
```

The probe uses fixed example parents and runs no search. It does not
replace the follow-up protocol's 20-slot-per-task technical check.

For the formal protocol v4 check, use CPython 3.12.3 and
`scripts/requirements-phase4-linux-py312.lock`. Supply the frozen
NAS validation lookup and bin edges under
`artifacts/controlled_attribution/nas201/` (or use `--nas-table` and
`--nas-grid`). From a clean, committed checkout:

```bash
python3 scripts/run_deepseek_selector_check.py prepare --output /tmp/ds-v4-offline
python3 scripts/run_deepseek_selector_check.py technical \
  --prepared /tmp/ds-v4-offline --output /tmp/ds-v4-live
```

`prepare` does not use a secret or network; it checks Binary geometry and
initial coverage, then exercises all arms with stubbed DeepSeek and verifies
pairing and structured logs. `technical` requires `DEEPSEEK_API_KEY` and sends
20 technical proposal slots per task (up to three attempts per slot), solely
from the sealed initial archives at seed 305901. It saves the dated provider
mapping, a structured attempt/slot ledger, and the per-task 19-of-20 result.
Neither command collects confirmatory data or changes OSF.

### Exercise the full collection driver offline

Use the same pinned environment and frozen NAS inputs. The stub mode uses
separate diagnostic seeds (`305951`–`305975`), never reads an API key, and
does not contact DeepSeek or OSF:

```bash
python3 scripts/run_deepseek_selector_collection.py stub \
  --scenario baseline --output /tmp/ds-v4-stub-baseline
python3 scripts/run_deepseek_selector_collection.py stub \
  --scenario recovery --output /tmp/ds-v4-stub-recovery
python3 scripts/run_deepseek_selector_collection.py stub \
  --scenario pause --output /tmp/ds-v4-stub-pause
```

The baseline should complete all 40 matched sets. Recovery should replace
one NAS set, exhaust the Binary reserves, and mark Binary descriptive-only.
Pause should stop without consuming a reserve. Recovery and pause intentionally
return a nonzero exit status. Keep their ledgers; that status is expected.
Use `python3 scripts/audit_deepseek_stub_collection.py /tmp/ds-v4-stub-baseline`
to check the on-disk records independently; use the corresponding directory
for either fault scenario.

The separate `collect` command is for authorized collection only after the
OSF registration is effective. It requires the registration URL, the
archived passing technical-check ZIP, a fresh output directory, and the
DeepSeek runtime key. The URL is recorded as operator-supplied provenance;
the launcher checks its shape and does not query OSF or certify its status.
It does verify the technical evidence and frozen inputs before any generation
request, and archives the current provider mapping for the batch. The
technical-check ZIP must contain the `offline/` and `live/` output directories
from the two `run_deepseek_selector_check.py` commands above. If
collection pauses or the driver is interrupted, keep the output directory
and reconcile the ledgers before any restart. The driver has no automatic
resume and will not overwrite a batch.

### Analyze a sealed DeepSeek v4 collection

Use CPython 3.12.3, NumPy 2.5.5, and SciPy 1.18.1 from the same
lockfile. Keep the sealed ZIP and its `SHA256SUMS` sidecar in private
storage. The offline analyzer has no input defaults and needs no API key.
When the analysis is authorized, give it the exact frozen bundle and a
new output filename:

```bash
python3 -B scripts/analyze_deepseek_selector_v4.py \
  --archive /private/seal/collection.zip \
  --sidecar /private/seal/SHA256SUMS \
  --output /private/reports/deepseek-v4-analysis.json
```

The ZIP basename must match the sidecar. The analyzer verifies the outer
and member checksums and reconciles the terminal collection receipts
before calculating endpoints. An incomplete task contributes only
descriptive results; its place in the two-task Holm family is kept at
`p=1` for the adjustment only. Paused and stub collections are not
accepted. The report contains the paired AUC interaction, the two
registered signed-rank tests, paired descriptive intervals, AUC gain
components, and separate behavior and resource diagnostics. Only the
interaction tests are confirmatory; the gain components are arithmetic
contributions, not causal mediation.

To check the analysis without opening the study data, run the synthetic
tests in the pinned environment:

```bash
python3 -B -m unittest discover -s tests -p 'test_deepseek_selector_v4_*.py'
```

## Analyze saved Phase 4 runs

The descriptive analysis reads the local Phase 4 release and prints
arm means, paired bootstrap intervals, and call accounting as JSON
without launching runs or accessing raw logs. The separate inference
script verifies Wilcoxon and Holm against the frozen inspection records:

```bash
uv run python scripts/confirmatory_descriptives.py artifacts/phase4/release
```

For inference verification, use the pinned SciPy environment in the
[reanalysis guide](docs/PHASE4_REANALYSIS.md).

To generate both trajectory figures and the NAS grid maximum, also pass
the compact feasibility lookup table and its frozen bin edges:

```bash
pilot=artifacts/controlled_attribution/nas201
uv run python scripts/confirmatory_descriptives.py artifacts/phase4/release \
  --nas-grid "$pilot/nas201_compact_cifar10_valid.jsonl" "$pilot/nas201_bin_edges.json" \
  --figure artifacts/phase4/block-a-anytime.pdf \
  --allocation-figure artifacts/phase4/generator-allocation-anytime.pdf
```

For the archive decomposition and resource accounting (tested on Python 3.12):

```bash
python3 -m pip install -r scripts/requirements-archive.txt
release=artifacts/phase4/release
python3 scripts/archive_diagnostics.py "$release" --output archive-diagnostics.json
python3 scripts/_section8_bundle.py "$release" --output section8-reproduced.json
```

For search-only Sokoban repair and playability, install
`scripts/requirements-sokoban-replay.txt` and supply the frozen grid from
the Phase 4 snapshot. This replays and validates only the random
initialization, then subtracts its exact counters. It does not call an LLM.

```bash
python3 -m pip install -r scripts/requirements-sokoban-replay.txt
PYTHONPATH="$PWD" python3 scripts/archive_diagnostics.py "$release" \
  --sokoban-edges artifacts/controlled_attribution/pcg/sokoban_v0_bin_edges_structural_counts.json \
  --output archive-diagnostics.json
```

New local releases built with `python3 scripts/build_phase4_release.py --output /path/to/new-release`
include these scripts and dependency files together under `analysis/`.
The search-only replay still needs the LifeManifold source on `PYTHONPATH`
and the frozen Sokoban grid.
See the [one-command reanalysis guide](docs/PHASE4_REANALYSIS.md) for the
locked environment, checksum manifest, and optional inputs.

## Documentation

| Start here | |
| --- | --- |
| [Phase 5 manuscript](papers/phase5/README.md) | Controlled attribution study and reproducibility notes |
| [Architecture](docs/ARCHITECTURE.md) | Package map, two CLI paths |
| [MAP-Elites](docs/MAPELITES.md) | Illuminator, archives, schedulers |
| [WorldSpace](docs/WORLDSPACE.md) | Simulator, `WorldSpec`, generators |
| [Surrogate](docs/SURROGATE_MODEL.md) | Hints, buffer, acquisition (`shadow` / `filter`) |
| [Dashboard](docs/DASHBOARD.md) | Streamlit setup and pages |

| Also | |
| --- | --- |
| [Domains](docs/DOMAINS.md) | Maze / dungeon / sphere runners (not main CLI) |
| [Formulas](docs/FORMULAS.md) | Metrics and fitness definitions |
| [Protocol freeze timeline](artifacts/PROTOCOL_FREEZE_TIMELINE.md) | Lock / extension / reporting ledger (not in the journal PDF) |

## License

[MIT](LICENSE) — © 2026 Artem Starovoitov
