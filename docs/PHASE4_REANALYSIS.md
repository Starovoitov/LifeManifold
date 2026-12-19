# Reanalyze the saved Phase 4 runs

Use the built release directory as `release`. The original run directories
and raw provider messages are not needed. Tested on Linux x86-64 with
CPython 3.12. The version lock pins NumPy 2 and SciPy (which determines
the signed-rank implementation), among other dependencies. Installing it
requires access to the package index and the pinned PCG Benchmark source;
the analyses do not need an LLM API key.

If working with an older local copy without `SHA256SUMS`, rebuild from the
original run directories with `python3 scripts/build_phase4_release.py --output /path/to/phase4-release`.

```bash
release=/path/to/phase4-release
python3.12 -m pip install -r "$release/analysis/requirements-phase4-linux-py312.lock"
python3.12 "$release/analysis/reproduce_phase4.py" "$release" --output reproduced
```

The command verifies all packaged files against `SHA256SUMS` and writes
the inference check, descriptives, archive decomposition, resource summary,
coverage and within-cell replacement diagnostics, completed-call
distributions, and figures to a new directory outside the release.
Inference uses the saved AUCs paired by seed and compares full-precision
values and decisions to the frozen inspection JSON. It does not modify the
inspections. The four unadjusted tests for the two additional NAS checks
stay outside the six confirmatory Holm families.

`review-exploratory-diagnostics.json` reports the seed-level differences,
sign counts, rank-biserial effects, and global Holm sensitivity over the
ten original tests. It also reports the two exploratory Block A
interactions and paired bootstrap intervals for the difference between
the selector and generator gaps and for call savings. These diagnostics
do not replace the registered inference. `registered-auc-differences.pdf`
uses only the saved run summaries. A checksum manifest checks file
integrity relative to the manifest; it is not proof of preregistration.

To add the exact NAS ceiling to the anytime plots and include search-only
Sokoban diagnostics in the same command, supply these separately held inputs:

```bash
code=/path/to/LifeManifold
nas="$code/artifacts/controlled_attribution/nas201"
pcg="$code/artifacts/controlled_attribution/pcg"
python3.12 "$release/analysis/reproduce_phase4.py" "$release" --output reproduced-full \
  --nas-grid "$nas/nas201_compact_cifar10_valid.jsonl" "$nas/nas201_bin_edges.json" \
  --sokoban-edges "$pcg/sokoban_v0_bin_edges_structural_counts.json" --runner-root "$code"
```

The native search runner is not bundled. For the Sokoban diagnostic,
the runner replays and validates the random initialization to subtract its
repair and playability counts. This does not rerun LLM search.

## Edit-distance histograms

The manuscript's F-B LLM histograms are in `llm-edit-distances.json` when
the release is built with `--include-edit-distances`. The histogram records
contain counts only, not parent or candidate genotypes, prompts, or
responses. These counts cannot be recomputed from the released files.
To regenerate them and include them in a new local copy of the release,
run the following from the LifeManifold checkout using the pinned Python
environment and the original Phase 4 inputs:

```bash
python3.12 scripts/build_phase4_release.py --include-edit-distances --output /path/to/phase4-review-release
```

The builder reads private provider records locally, matches each accepted
LLM proposal to its parent, and packages only the derived counts alongside
the sanitized call metadata. The native parser and Sokoban repair are
used to compute the before/after edit histograms. Do not copy the source
logs into the release.

## Licensing and availability

`LICENSE-CODE` is the MIT notice for the bundled LifeManifold analysis code.
It does not grant rights to third-party data or set the license for the
study outputs. The [NATS-Bench upstream MIT license](https://github.com/D-X-Y/NATS-Bench/blob/main/LICENSE.md)
covers its software and documentation; its download instructions do not
identify terms for redistributing the separate benchmark data or a derived
lookup. The compact NAS lookup is not bundled.
[PCG Benchmark](https://github.com/amidos2006/pcg_benchmark/blob/cd0f55b26c412a26e8797193e5417f5e651cf6cd/README.md#license)
documents MIT terms for its code, which is installed from the pinned revision
rather than redistributed here. The included Sokoban grids were
generated in the study, not copied from the upstream package.
A data license and permanent archive identifier for the study outputs
have not yet been assigned.
