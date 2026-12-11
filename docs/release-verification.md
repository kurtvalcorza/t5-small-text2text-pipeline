# Release verification

`tutorials/t5_small_text2text_colab.ipynb` (`TASK-INFERENCE`) is a **release candidate** until
the exact notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests,
JSON validation, code-cell compilation, and `tools/validate_release_assets.py` are necessary
checks but are **not** runtime evidence under DIMER Notebook Specification 2.5, which the notebook declares (revisions from the 2026-10-05 review fixes until the tier C review fixes declared 2.2; earlier ones declared 2.0). This file is
the durable release-gate record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no
  persisted outputs or execution counts; no unresolved placeholder markers; every code cell
  is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `TASK-INFERENCE`
  profile, the notebook-spec version and the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`,
  `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST6, PAR1–PAR3): no clone, repository install or repository import on the primary
  path; exactly one cell tagged `embedded_module` equal to `src/t5_small_text2text_pipeline/pipeline.py` after the generator's documented
  rewrites; the inline `MANIFEST` equal to the committed 7-entry snapshot manifest and the inline `PINS` equal to
  the `pyproject.toml` runtime pins; the notebook byte-identical to `tools/build_notebook.py` output; exactly two kernel cells (the isolated `uv` install — pinned `uv` wheel by digest, managed CPython, the carried hash lock `tutorials/requirements-colab.lock.txt` with `--require-hashes --only-binary :all:` — and the router), no kernel `pip` and no restart instruction; `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` are bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision is
  a 40-hex immutable commit, and the same identity string appears in `README.md`,
  `MODEL_CARD.md`, and `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `T5SmallText2TextPipeline.from_pretrained(weights_dir=...)`, `validate_inputs`, `generate(text, max_new_tokens=..., num_beams=...)`, `evaluation_report`), the ceiling print
  (`MAX_TEXT_CHARS`, `MAX_INPUT_TOKENS`, `MAX_NEW_TOKENS`, `MAX_NUM_BEAMS`, `DEFAULT_MAX_NEW_TOKENS`, `DECISION_RULE`, `TASK_PREFIXES`), the exports, the learner-facing statements (original T5 not FLAN, the pipeline invents no prefix, greedy argmax as the default decision rule, no probability or score emitted, ROUGE-1/2/L beside the Lead-1 baseline on the pinned referenced sample, the guided-layer markers, inputs above the token ceiling rejected not truncated, named exclusions) and the
  gated-off BYOD default listed in the validator; forbidden patterns (credential-in-URL, any `git clone` /
  `github.com` / repository import on the primary path, a mutable `revision='main'`, direct
  `from transformers import` / `T5ForConditionalGeneration` / `T5TokenizerFast` / `from huggingface_hub import` /
  `model.generate(` use **outside the carried module cell**,
  `trust_remote_code=True`, `pickle.load`, `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no
  document makes an unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, required heading order, and
  immutable provenance.

CI also installs the pinned CPU-only torch wheel plus `transformers`, `tokenizers`, `sentencepiece`, `huggingface-hub`, `safetensors` and `numpy`, runs `ruff`, `tools/build_notebook.py --check`, and the
offline unit suite (`tests/test_pipeline.py`, `tests/test_role_helpers.py`, `tests/test_notebook_parity.py`; injected runner and token counter, no weights). These are
source/provenance and unit checks. They are **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel | Kaggle CPU kernel, Python 3.12 image | Reproducible clean-room executor of the same class; the notebook is pushed verbatim plus one leading shim cell that provides `google.colab` and chdirs to a scratch directory (no repository checkout is needed — the notebook is standalone) |
| Local Windows-venv harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, `CUDA_VISIBLE_DEVICES=-1` | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and not promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU (or CUDA) runtime (Colab, or the Kaggle
   executor above) with **no repository checkout** and a clean model cache;
3. run the notebook top-to-bottom once, with **no runtime restart**, without editing implementation cells (form parameters at their
   defaults for the sample path: `USE_BYOD = False`, `BYOD_PATH = ''`, `GEN_MAX_NEW_TOKENS = 64`, `NUM_BEAMS = 1`), and record `restarted: false`;
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`);
5. verify every default-path stage completes:
   - the isolated environment built from the carried hash lock (Section 1 prints the isolated Python 3.12.12 and the kernel's), with no GitHub access;
   - the carried module cell executing (defining `T5SmallText2TextPipeline`, `validate_inputs`, `evaluation_report` and the ceilings) with no import of the repository package;
   - the two synthetic prefixed inputs authored in code with their text SHA-256 printed, and the ceilings (`MAX_TEXT_CHARS` 20000, `MAX_INPUT_TOKENS` 512, `MAX_NEW_TOKENS` 512, `MAX_NUM_BEAMS` 8, `DEFAULT_MAX_NEW_TOKENS` 64), `DECISION_RULE` and the four `TASK_PREFIXES` surfaced, and `validate_inputs` writing `outputs/t5_small_text2text_input_manifest.json` (verdict `accepted`, both inputs recognised by a known prefix, one recorded rejection finding from the `num_beams` ceiling probe);
   - pinned `google-t5/t5-small` acquisition at the immutable revision through the carried module, the inline `MANIFEST` asserted against the module identity and written to `weights/t5-small/`:
     `stage_missing_files(WEIGHTS_DIR, allow_download=True)` reports `['model.safetensors']` on a
     clean runtime, `verify_snapshot` returns its dict (7 files), and `from_pretrained(weights_dir=WEIGHTS_DIR)`
     loads from the verified directory with `source` `local-snapshot`;
   - `generate` returning, per input, `text`, `input_tokens`, `generated_tokens`, `stopped_by`, `known_prefix` and the echoed `generation` settings, with every sanity check `True`; record the two outputs, token counts and `stopped_by` values (the card-pass CPU smoke returned `Das Haus ist wunderbar.` for the translation, 11 → 5 tokens stopped by `eos`; a different output on another runtime is a finding to record, not a failure by itself, because no metric is asserted);
   - `fetch_reference_sample()` accepting the pinned SciTLDR-A file (1,204,107 bytes, SHA-256 `fb42dd6c…`) and returning 20 items; `evaluation_report` writing `outputs/t5_small_text2text_evaluation_report.json` with verdict `sample-sanity`, three ROUGE metrics and the Lead-1 baseline (27.22 / 11.12 / 22.22); record the three model scores and the count of outputs stopped by `max_new_tokens`;
   - `outputs/t5_small_text2text_inputs_evaluation_report.json` with verdict `not-measurable` for the authored inputs;
   - `outputs/t5_small_text2text_result.json`, `outputs/t5_small_text2text_generations.csv` and `outputs/t5_small_text2text_reference_generations.csv` written with `NOTEBOOK_SOURCE`, model revision,
     model licence, runtime versions and device;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device),
   model identifier and immutable revision, whether the model cache was clean, outcome, produced
   outputs, and any warning or applicable `SHOULD` deviation in the table below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release.

## Recorded executions

Notebook identity is the Git blob id of `tutorials/t5_small_text2text_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/t5_small_text2text_colab.ipynb`). Wall times, when recorded,
are the sum of per-cell times reported by the executor and include installs and the model download;
they are measurements for the stated runtime, not general estimates.

### Manual clean-runtime evidence

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-14 | `e77fa79` / `caf0327ec98f` | Kaggle CPU (`kurtvalcorza/dimer-nb2-t5-small-text2text` v1) | Default sample path | 215.2 s | **PASSED** — 8/8 ok code cells executed cleanly, 16 files, 244 MB staged. Not recorded: restart status, runtime versions, the generated outputs. This was the earlier notebook (kernel `pip` install with a restart guard, no referenced sample, spec 2.0). |
| 2026-10-09 | `77f629f` / `7cdec4b16f48` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (session `suite-t5-77f629f-daab`) — not a browser Run all | Default sample path (`USE_BYOD = False`, `GEN_MAX_NEW_TOKENS = 64`, `NUM_BEAMS = 1`) | 112.2 s | **PASSED** — 10/10 code cells in order, 0 error outputs, `restarted: false` (no output asks for a restart; the carried-module cell is silent by design). Isolated env: 48 locked packages, CPython 3.12.12 (kernel 3.13.15), setup 65 s; torch 2.14.0+cu130, transformers 4.57.6, `cuda:0`, model `google-t5/t5-small` @ `df1b051c4962` staged clean (7 files, 244,236,215 bytes, `source` `local-snapshot`). Authored inputs: En→De `Das Haus ist wunderbar.` (11 → 5 tokens, `eos`); summary 127 → 43 tokens, `eos`; input manifest `accepted` with the `num_beams` probe rejected. SciTLDR-A 20 items: ROUGE-1/2/L 28.62 / 10.72 / 22.51 vs Lead-1 27.22 / 11.12 / 22.22, verdict `sample-sanity`, 0 stopped by `max_new_tokens`; authored inputs `not-measurable`; six exports written. Evidence: `docs/execution-evidence/2026-10-09-77f629f/` (executed notebook SHA-256 `766adec5050d…`). Not exercised: REL12 BYOD, the `NUM_BEAMS = 4` activity. |
| 2026-10-25 (07:34:08 UTC start) | `a353e77` (PR #8 head) / `e82d281c6e85` (tier C review fixes) | Colab CLI sequential execution (`colab exec -f`, not a browser Run all), fresh Colab Tesla T4 (session `suite-t5-a353e77-daab`) | Default sample path (`USE_BYOD = False`, `GEN_MAX_NEW_TOKENS = 64`, `NUM_BEAMS = 1`) | 96.3 s | **PASSED** — 10/10 code cells in order in `exec.log`, one pass, no restart, 0 error outputs, input notebook unchanged; isolated env 48 locked packages, CPython 3.12.12 (kernel 3.13.16), setup 50 s; `cuda:0`, `source` `local-snapshot`. Authored inputs: En→De `Das Haus ist wunderbar.` (11 → 5 tokens, `eos`); summary 127 → 43 tokens, `eos`; input manifest `accepted` with the `num_beams` probe rejected. SciTLDR-A 20 items: ROUGE-1/2/L 28.62 / 10.72 / 22.51 vs Lead-1 27.22 / 11.12 / 22.22, verdict `sample-sanity`, 0 stopped by `max_new_tokens`; authored inputs `not-measurable`. Every metric equals the 2026-10-09 run and the numbers the notebook quotes. Not exercised: REL12 BYOD, the `NUM_BEAMS = 4` activity. Evidence: `docs/execution-evidence/2026-10-25-a353e77/` — SHA-256 captured → committed: `t5_small_text2text_colab_a353e77_colab-cli-t4_default.ipynb` `bba5329becdb39cd1b62bc47a337e3ac501fd6b669ef0f6fead8cf2f80086afb` → unchanged (no local path); `exec.log` `5324d9b34856ad8e09a92b5d3c8498df5702dac8fbb2970f7ee42fc5b3cc8868` → `8b52354641a1cfb0a37e0832ee1e2d68e3c705107fc8940189690e2b0bf5f493` (2 local-path replacements); `run_summary.json` `17584f95bbecd582e02ac302d2f853a08a2cce5eab82ec6f13f371c345bc9807` → unchanged (no local path). |
| 2026-10-25 (12:19:28 UTC start) | `524353b` (PR #8 head) / `622b9ef3675c` (prose kept true across runs) | Colab CLI sequential execution (`colab exec -f`, not a browser Run all), fresh Colab Tesla T4 | Default sample path (`USE_BYOD = False`, `GEN_MAX_NEW_TOKENS = 64`, `NUM_BEAMS = 1`) | 107.9 s | **PASSED** — 10/10 code cells in order in `exec.log`, one pass, no restart, 0 error outputs, input notebook unchanged (git blob `622b9ef3675c14c59319e5a93245ba8f314ab52d` at full SHA `524353b93388890d0c726d0a78af3ad4de9f2c8a`; captured executed-notebook SHA-256 equals `run_summary.json` `executed_sha256`); isolated env 48 locked packages, CPython 3.12.12 (kernel 3.13.16), setup 52 s; `cuda:0`, `source` `local-snapshot`. Authored inputs: En→De `Das Haus ist wunderbar.` (11 → 5 tokens, `eos`); summary 127 → 43 tokens, `eos`; input manifest `accepted` with the `num_beams` probe rejected. SciTLDR-A 20 items: ROUGE-1/2/L 28.62 / 10.72 / 22.51 vs Lead-1 27.22 / 11.12 / 22.22, verdict `sample-sanity`, 0 stopped by `max_new_tokens`; authored inputs `not-measurable`. Every metric equals the 2026-10-09 and the earlier 2026-10-25 runs, and every run-derived number the notebook prose quotes (Lead-1 27.22 / 11.12 / 22.22, ROUGE-1 28.62, about 2 minutes on a Colab T4) holds for this run. Not exercised: REL12 BYOD, the `NUM_BEAMS = 4` activity. Evidence: `docs/execution-evidence/2026-10-25-524353b/` — SHA-256 captured → committed: `t5_small_text2text_colab_524353b_colab-cli-t4_default.ipynb` `3a8ca2351e13dcc1d211ad4c6355d5181bdec5892f43ecabe33aacbafe17777d` → unchanged (no local path); `exec.log` `cc22c21167dc104cb6b4ba6be8568c12bb212e6a911d08f7e6c4518649b3a367` → `00731537cfb11bebf86f0bf637b722a81a80983522a1872e675698f4111c985b` (2 local-path replacements); `run_summary.json` `3c7f7852fb62e77cfc6cfef761b1ab54d520f7b541b0647390d5f416facba34e` → unchanged (no local path). |
| 2026-10-25 (19:05:35 UTC start) | `58f2a8e` / `6f0d7ada` (PR #8 head; historical wording revision; final confirming run; fetched at the full SHA and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4, via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log | Default sample path, no overrides, input unchanged; captured executed-notebook SHA-256 `33850804774378f20e58d7ff91c0b49e3cb3ea54f6f9c9364ca9d387bdfb974b` equals `run_summary.json` `executed_sha256` | 107.5 s session wall | **PASSED — one pass, no restart, 0 errors, 10/10 code cells.** Isolated env 48 locked packages, CPython 3.12.12 (kernel 3.13.16), setup 59 s; `cuda:0`, `source` `local-snapshot`. Authored inputs: En→De `Das Haus ist wunderbar.` (11 → 5 tokens, `eos`); summary 127 → 43 tokens, `eos`. SciTLDR-A 20 items: ROUGE-1/2/L 28.62 / 10.72 / 22.51 vs Lead-1 27.22 / 11.12 / 22.22, verdict `sample-sanity`, 0 stopped by `max_new_tokens`; authored inputs `not-measurable`. Not exercised: REL12 BYOD, the `NUM_BEAMS = 4` activity, a browser Run all (REL2). Final confirming run under the 2026-10-26 historical-wording ruling (drift recorded under that revision). Evidence `docs/execution-evidence/2026-10-25-58f2a8e/` — SHA-256 captured → committed: `t5_small_text2text_colab_58f2a8e_colab-cli-t4_default.ipynb` `33850804774378f20e58d7ff91c0b49e3cb3ea54f6f9c9364ca9d387bdfb974b` → unchanged (no local path); `exec.log` `6b9f7cd0552234545ca87237c3e0976f4ebb5dbae5346523a69f8020e68db5ba` → `96b9a80826645464ec572de857c96de780bd3486859cbfce27a54474b88e4fc2` (2 local-path replacements); `run_summary.json` `e5f3934055230b1e9fb045bef41b40369f174539c516d273d1c5226c7554f616` → unchanged (no local path) |
| 2026-12-11 (12:08:02 UTC start) | `8bf0383` (branch `deps/transformers-5.20.2`) / `08db0c91` (the current blob) | Colab CLI sequential execution (`colab exec -f`, not a browser Run all), fresh Colab Tesla T4 (session `suite-t5-8bf0383-daab`, released); transformers 5.20.2 | Default sample path (`USE_BYOD = False`, `GEN_MAX_NEW_TOKENS = 64`, `NUM_BEAMS = 1`), no overrides | 136.3 s session wall | **PASSED — one pass, no restart, 0 errors, 10/10 code cells.** Authored inputs: En→De `Das Haus ist wunderbar.` (11 → 5 tokens, `eos`); summary 127 → 43 tokens, `eos`. SciTLDR-A 20 items: ROUGE-1/2/L 28.62 / 10.72 / 22.51 vs Lead-1 27.22 / 11.12 / 22.22, verdict `sample-sanity`, 0 stopped by `max_new_tokens`; authored inputs `not-measurable`. Every printed result equals the 2026-11-03 run of `583d75cc` (4.57.6), after the masking stated in the section below. Evidence `docs/execution-evidence/2026-12-11-8bf0383/`; see "Hosted Colab T4 run of blob `08db0c91`" below. Not exercised: the scripted DAT20 refusal for this blob, REL12 BYOD, the `NUM_BEAMS = 4` activity, a browser Run all (REL2). Status stays **Candidate** |

### Hosted Colab T4 run of blob `08db0c91` (2026-12-11, transformers 5.20.2)

This run executed `8bf038326566d9fa8bd1e4145664a2ecd2ed8386` (branch `deps/transformers-5.20.2`), notebook `tutorials/t5_small_text2text_colab.ipynb` blob `08db0c9185ac981428b202f5c0e3ae076b74d95c`, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all`; the Colab CLI version is not recorded in `exec.log` or `run_summary.json`. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`. All 26 cells have the same ids, order and source as the blob. This blob is the current blob; the runs of `583d75cc` and earlier blobs are history (REL14).

**One pass, no restart, 0 errors** (default path, 2026-12-11 12:08:02 UTC start). Default settings, no overrides; session `suite-t5-8bf0383-daab`; wall 136.3 s (`wall_s`); `code_cells` 10, all logged in order by `exec.log` (`executed_cells` 9: the cells that printed output); 0 errors. Isolated environment: Python 3.12.12 (kernel 3.13.18), 61 locked packages, setup 65 s, torch 2.14.0+cu130, transformers 5.20.2, `cuda:0`. Retained evidence: [`execution-evidence/2026-12-11-8bf0383/`](execution-evidence/2026-12-11-8bf0383/).

Printed by the run (verbatim lines from the executed outputs):

```text
{'verified_files': 7, 'revision': 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4'}
{'verdict': 'sample-sanity', 'items': 20, 't5_small': {'rouge1': 28.62, 'rouge2': 10.72, 'rougeL': 22.51}, 'lead_1': {'rouge1': 27.22, 'rouge2': 11.12, 'rougeL': 22.22}, 'stopped_by_max_new_tokens': 0}
{'inputs_verdict': 'not-measurable', 'inputs_reason': 'the evaluated sample has no reference outputs', 'inputs_metrics': []}
```

**Comparison with transformers 4.57.6.** The baseline is the latest committed 4.57.6 run, the 2026-11-03 default run of `583d75cc` ([`execution-evidence/2026-11-03-0fa148e/`](execution-evidence/2026-11-03-0fa148e/)). The printed lines of the two executed notebooks were compared one by one, with this masking: hex digests of 12 or more characters, clock times, durations, process ids and `/content`, `/tmp`, `/root` and `/home` paths are masked; install, progress, loader-report and warning-notice lines are skipped. "Equal" below means equal after that masking. Every printed result is equal. The only compared line that differs is the runtime record, by the transformers version (4.57.6 to 5.20.2). Kernel Python patch release 3.13.16 to 3.13.18 and locked package count 48 to 61 also differ; they are on a skipped install line. One run per version does not show that the two versions always give the same result.

**Local-path redaction.** As for the earlier records, local run paths in `exec.log` were replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against its `run_summary.json` first.

| File (under `docs/execution-evidence/2026-12-11-8bf0383/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `t5_small_text2text_colab_8bf0383_colab-cli-t4_default.ipynb` | `00d3195aa795692eeab20dba171443fd6a271059ca2cbcfe2aca2e6fc420de0d` | `00d3195aa795692eeab20dba171443fd6a271059ca2cbcfe2aca2e6fc420de0d` (unchanged, no local path) |
| `exec.log` | `ce9a57f359ce045718989fe47e8948257232b6b16f7a82fff63a565bf4ac14e2` | `04007c8c464429043d4a24149d6b469e9fcf9c3c2a8b9b7bd2c1c6707474fac1` (2 local-path replacements) |
| `run_summary.json` | `6433765b79c8c41801b156031f47aded6774afe1115d599b2b0456cac6e69c6a` | `6433765b79c8c41801b156031f47aded6774afe1115d599b2b0456cac6e69c6a` (unchanged, no local path) |

Not exercised by this run: the scripted DAT20 refusal under transformers 5.20.2 (last recorded for `583d75cc`), an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), the optional `NUM_BEAMS = 4` activity, and every other open gate named in this file; this run closes none of them.

### Hosted Colab T4 runs of blob `583d75cc` (2026-11-03)

History (REL14): `583d75cc` was the current blob on 2026-11-03; the 2026-12-07 filelock 4.3.3 merge replaced it with `96cb06b2` (no recorded hosted run) and the transformers 5.20.2 change replaced that with `08db0c91` (its record is above). These records are kept as they were written.

These runs executed `main` at `0fa148e5e2596c19bf70664098a2fed1536f9332`, notebook `tutorials/t5_small_text2text_colab.ipynb` blob `583d75ccd613b5c423ea78a8a19190dc4f36167d`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-03 10:47:21 UTC start). Default settings, no overrides; session `suite-t5-0fa148e-daab`; wall 118.7 s (`wall_s`); `code_cells` 10, all logged in order by `exec.log` (`executed_cells` 9: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-03-0fa148e/`](execution-evidence/2026-11-03-0fa148e/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 7, 'revision': 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4'}
{'verdict': 'sample-sanity', 'items': 20, 't5_small': {'rouge1': 28.62, 'rouge2': 10.72, 'rougeL': 22.51}, 'lead_1': {'rouge1': 27.22, 'rouge2': 11.12, 'rougeL': 22.22}, 'stopped_by_max_new_tokens': 0}
{'inputs_verdict': 'not-measurable', 'inputs_reason': 'the evaluated sample has no reference outputs', 'inputs_metrics': []}
```

**Refused as designed** (DAT20 refusal record, 2026-11-03 10:50:42 UTC start, blob `583d75cc`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'`. The suite cut the run copy right after the refusing cell `t5_small_text2text-16`, dropping 9 cells (4 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `5949a3e2fe9647d9c7579a28056d1f02aeb40003f5d1043882c180b150ae5ef2` (Git blob `e40949db`), equal to the summary's `run_copy_sha256`. Its 6 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: california_housing_test.csv: a CSV needs a header with an `input` column (and optionally `reference`); fix the input and run this cell again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 9 cut cells, which did not run in it. Session `suite-t5-0fa148e-daab`, wall 94.1 s. Retained evidence: [`execution-evidence/2026-11-03-0fa148e-refusal/`](execution-evidence/2026-11-03-0fa148e-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-03-0fa148e/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `t5_small_text2text_colab_0fa148e_colab-cli-t4_default.ipynb` | `7f937e8ba634b86582ea35d9473688ed4f94c8a39bc750a0c705dd0119dda630` | `7f937e8ba634b86582ea35d9473688ed4f94c8a39bc750a0c705dd0119dda630` (unchanged, no local path) |
| `exec.log` | `0c4e97048a69e59c586ee76a09b9e9fcbe633c0d50f33a95254902821317eb4c` | `15e0b3fd7fcb0a6a98f5c53529b641f31e5eeda182bbae12aa58fee4f92cb5ee` (2 local-path replacements) |
| `run_summary.json` | `a2c0d7851c71c09795305324d69c77b10ae3c1cad90db47711ce6fe2ad15cdc8` | `a2c0d7851c71c09795305324d69c77b10ae3c1cad90db47711ce6fe2ad15cdc8` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-0fa148e-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `t5_small_text2text_colab_0fa148e_colab-cli-t4_refusal.ipynb` | `41d95226f49697156332cebbd493f7058408d79815a541a729563c37f6f36d3e` | `41d95226f49697156332cebbd493f7058408d79815a541a729563c37f6f36d3e` (unchanged, no local path) |
| `exec.log` | `69ca75863470f8bf6cbc94f064d3c329fc3558a344be9bf231580dd2b6def1fe` | `807c8414131d7f6b548220ef5fbf019816f54f25c57230060401bab91db5b4d2` (2 local-path replacements) |
| `run_summary.json` | `8218736d2eb8656a40c5af177e946874d940932e17635d87e0d8c206249f2fff` | `8218736d2eb8656a40c5af177e946874d940932e17635d87e0d8c206249f2fff` (unchanged, no local path) |
| `run_copy.ipynb` | `5949a3e2fe9647d9c7579a28056d1f02aeb40003f5d1043882c180b150ae5ef2` | `5949a3e2fe9647d9c7579a28056d1f02aeb40003f5d1043882c180b150ae5ef2` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 runs of blob `e2c687a4` (2026-10-29)

These runs executed the PR head `713feb8b6f4450ea2542e91692405a089739ff3a`, notebook `tutorials/t5_small_text2text_colab.ipynb` blob `e2c687a4bbda3ed36b78b1732ef28479a4f19288`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-29 14:31:38 UTC start).** Default settings, no overrides; session `suite-t5-713feb8-daab`; wall 141.0 s (`wall_s`); `code_cells` 10, `executed_cells` 9, 0 errors. Retained evidence: [`docs/execution-evidence/2026-10-29-713feb8/`](execution-evidence/2026-10-29-713feb8/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 7, 'revision': 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4'}
{'verdict': 'sample-sanity', 'items': 20, 't5_small': {'rouge1': 28.62, 'rouge2': 10.72, 'rougeL': 22.51}, 'lead_1': {'rouge1': 27.22, 'rouge2': 11.12, 'rougeL': 22.22}, 'stopped_by_max_new_tokens': 0}
{'inputs_verdict': 'not-measurable', 'inputs_reason': 'the evaluated sample has no reference outputs', 'inputs_metrics': []}
```

**DAT20 refusal record (2026-10-29, blob `e2c687a4`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `t5_small_text2text-16`, dropping 9 cells (4 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `334d40b0f37f7ca61d53f75bc10f28167a65f6aa6859b784892a41c877d078ad` (Git blob `6f4b618d`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: california_housing_test.csv: a CSV needs a header with an `input` column (and optionally `reference`); fix the input and run this cell again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 9 cut cells, which did not run in it. Session `suite-t5-713feb8-daab`, wall 97.5 s. Retained evidence: [`docs/execution-evidence/2026-10-29-713feb8-refusal/`](execution-evidence/2026-10-29-713feb8-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-10-29-713feb8/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `t5_small_text2text_colab_713feb8_colab-cli-t4_default.ipynb` | `e9b00edd4d9b59242c719940128a0f7edd7cdf6085168e99d35e7b5b432548d2` | `e9b00edd4d9b59242c719940128a0f7edd7cdf6085168e99d35e7b5b432548d2` (unchanged, no local path) |
| `exec.log` | `2eb8ae8c5af1c46df0bb20fe7b2628ff918b1b07ff0da8ae9660e9a23f0f3d3b` | `d559b9420f9985eda5162d8428ee2db450d4e9212eed66d899449f5e0cb67ab8` (2 local-path replacements) |
| `run_summary.json` | `343256b11a9e8bb769b022d147eda2868fba1201239c37c0fe530e0042c64449` | `343256b11a9e8bb769b022d147eda2868fba1201239c37c0fe530e0042c64449` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-29-713feb8-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `t5_small_text2text_colab_713feb8_colab-cli-t4_refusal.ipynb` | `092595c784a7d1281e675d91b199b6cb12a3f82dd6272fe646b5a9d0d0beeba0` | `092595c784a7d1281e675d91b199b6cb12a3f82dd6272fe646b5a9d0d0beeba0` (unchanged, no local path) |
| `exec.log` | `dae676e1c3e7a931267bee8eb7a44a4ab9c16188a906be510d6c165217090646` | `6307b667381e4c99df54faade436b0877b718dfd9679f7606cccc4507241380b` (2 local-path replacements) |
| `run_summary.json` | `a66717846dae79229d4f9df631528a9beccfd696e5870f9c0e7cfab7cec38bb2` | `a66717846dae79229d4f9df631528a9beccfd696e5870f9c0e7cfab7cec38bb2` (unchanged, no local path) |
| `run_copy.ipynb` | `334d40b0f37f7ca61d53f75bc10f28167a65f6aa6859b784892a41c877d078ad` | `334d40b0f37f7ca61d53f75bc10f28167a65f6aa6859b784892a41c877d078ad` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2).

## Current status

**Candidate (2026-12-11, REL14).** The current blob `08db0c91` (`8bf0383`, branch `deps/transformers-5.20.2`: transformers 5.20.2 and huggingface-hub 1.32.0, the recompiled lock and the eager attention pin) passed its default path on a hosted Colab Tesla T4 on 2026-12-11 (Colab CLI `colab exec -f`, not a browser `Run all`; 10/10 code cells, one pass, no restart, 0 errors, 136.3 s wall; ROUGE-1/2/L 28.62 / 10.72 / 22.51 beside Lead-1 27.22 / 11.12 / 22.22). Every printed result equals the 2026-11-03 run of `583d75cc` under transformers 4.57.6 (masking stated in the 2026-12-11 section above). Only the default path ran under 5.20.2: the scripted DAT20 refusal was not re-run for this blob (its last recorded run is of `583d75cc`, 2026-11-03), and neither was a hosted BYOD input. The hosted runs of earlier blobs, including `583d75cc` and `e2c687a4`, are history for it (REL14). The blob between `583d75cc` and this one, `96cb06b2` (`main` at `39c99b9`, after the 2026-12-07 filelock 4.3.3 merge), has no recorded hosted run. REL12 (a hosted BYOD run: path-based and upload, `.txt` and `.csv` with references, a refused Latin-1 file), REL2 (a browser `Run all`) and the optional `NUM_BEAMS = 4` activity stay open for this blob.

History (REL14): the blob `583d75cc` (`main` at `0fa148e`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03 and is history since the 2026-12-07 filelock 4.3.3 merge) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 10 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `t5_small_text2text-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `e2c687a4`, are history for it (REL14). REL12 (a hosted BYOD run: path-based and upload, `.txt` and `.csv` with references, a refused Latin-1 file), REL2 (a browser `Run all`) and the optional `NUM_BEAMS = 4` activity stay open for this blob.

History (REL14): **Historical wording revision (2026-10-26, code commit `22e983d`, regenerated in `edfd418`).** Markdown only, code cells unchanged. Following the 2026-10-26 ruling that run-derived numbers in the notebook are records, never expectations: the header and prerequisites give the recorded walls of all three Colab T4 runs (112.2 s `7cdec4b1`, 96.3 s `e82d281c`, 107.9 s `622b9ef3`) in place of "about 2 minutes"; the prerequisites' run-status clause "its CPU path has not been hosted-run" is removed; the quoted ROUGE scores (28.62 / 10.72 / 22.51 against Lead-1 27.22 / 11.12 / 22.22, equal in all three runs) name the three runs instead of "the previous blob … not re-run here". The regenerated notebook blob `6f0d7ada2fd5e06512ccff73b56938c19ee93ef1` was **Candidate**. Its hosted run: that exact blob (commit `58f2a8e`) ran in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, 10/10 code cells, 107.5 s; ROUGE-1/2/L 28.62 / 10.72 / 22.51 beside Lead-1 27.22 / 11.12 / 22.22; see its row under "Recorded executions"). The paths that blob's runs covered: the default path only. Remaining gates then: REL12 (a hosted BYOD run) and REL2 (a browser `Run all`). The run of `622b9ef3` and every earlier record are kept as history (REL14).

**History (REL14).** The blob `e2c687a4` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `2e236ec`) showed a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (10 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `t5_small_text2text-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); earlier blobs' runs are history (REL14).

Evidence files for the 2026-10-25 default run of blob `6f0d7ada` (final confirming run), copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-25-58f2a8e/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `t5_small_text2text_colab_58f2a8e_colab-cli-t4_default.ipynb` | `33850804774378f20e58d7ff91c0b49e3cb3ea54f6f9c9364ca9d387bdfb974b` | `33850804774378f20e58d7ff91c0b49e3cb3ea54f6f9c9364ca9d387bdfb974b` (unchanged, no local path) |
| `exec.log` | `6b9f7cd0552234545ca87237c3e0976f4ebb5dbae5346523a69f8020e68db5ba` | `96b9a80826645464ec572de857c96de780bd3486859cbfce27a54474b88e4fc2` (2 local-path replacements) |
| `run_summary.json` | `e5f3934055230b1e9fb045bef41b40369f174539c516d273d1c5226c7554f616` | `e5f3934055230b1e9fb045bef41b40369f174539c516d273d1c5226c7554f616` (unchanged, no local path) |

**Final confirming run: drift record (2026-10-26).** Under the 2026-10-26 ruling ("historical wording, then stop") the notebook prose is not changed again; a value this run printed that differs from the values the prose attributes to the named earlier runs is recorded here as drift, not fixed. Checked against this run's output: the ROUGE-1/2/L 28.62 / 10.72 / 22.51 and Lead-1 27.22 / 11.12 / 22.22 (given as equal in all three named runs), 0 outputs stopped by `max_new_tokens`, and the authored translation and summary all equal what the prose quotes; the wall (107.5 s) lies between the named runs' 96.3 s and 112.2 s; the Kaggle CPU and model-card timings are labelled as other runtimes and were not compared.

Drift: none — every run-derived value the prose quotes for the named runs was also printed by this run, or the prose labels it as another runtime's record.

Rule check: no expectation range, timing promise, run-status sentence or unlabelled run-derived number was found in the notebook prose.

**Previous blob (2026-10-26 record; history).** The previous blob is `tutorials/t5_small_text2text_colab.ipynb` `622b9ef3675c14c59319e5a93245ba8f314ab52d` (commit `524353b`, regenerated at `59c6f81`; markdown only: the wall times are now approximate, about 2 minutes on a Colab T4). That exact blob passed a Colab CLI sequential execution on a fresh Colab Tesla T4 on 2026-10-25 (10/10 code cells, one pass, no restart, 0 errors, 107.9 s; ROUGE-1/2/L 28.62 / 10.72 / 22.51 vs Lead-1 27.22 / 11.12 / 22.22, verdict `sample-sanity`; see the 12:19:28 UTC row under "Recorded executions"; evidence in `docs/execution-evidence/2026-10-25-524353b/`). This covers the **default path** only. Remaining gates: REL12 (a BYOD run, one input accepted and one refused) and REL2 (a browser run of the interactive journeys). The runs of earlier blobs, including the 2026-10-25 run of `e82d281c` described next, are history (REL14).

**Previous blob (history, REL14).** `tutorials/t5_small_text2text_colab.ipynb` blob `e82d281c6e8576eff4e46ec5ed8bbb1858da9474` (PR #8 head `a353e77`, tier C review fixes: markdown, the use notice, `metadata.dimer` and the `NOTEBOOK_SOURCE` record only) passed a Colab CLI sequential execution on a fresh Colab Tesla T4 at `a353e77` on 2026-10-25 (10/10 code cells, one pass, no restart, 0 errors, 96.3 s; see the 2026-10-25 row under "Recorded executions"; evidence in `docs/execution-evidence/2026-10-25-a353e77/`). This covers the **default path** only. Remaining gates: REL12 (a BYOD run, one input accepted and one refused) and REL2 (a browser run of the interactive journeys). Under REL14 the runs of earlier blobs recorded here are history for those blobs.

One clean-room run is recorded (the row above): the earlier notebook blob `caf0327ec98f` ran its default path on a Kaggle CPU kernel, which executed the standalone carrier — the carried module cell, the real `stage_missing_files` fetch of `model.safetensors` from the Hub, `verify_snapshot` and CPU generation — end to end without the repository. That run did not record its restart status, runtime versions or outputs.

The 2026-10-05 review fixes (`docs/reviews/2026-10-05-notebook-review/t5_small_text2text_colab_Fixes.md`) changed the notebook: an isolated, hash-locked `uv` environment replaces the in-kernel install, the default path now measures on a pinned referenced sample, BYOD accepts a path and references, and the guided layer was added. The regenerated notebook was then run on a hosted runtime: the review-fix blob `7cdec4b16f48` (commit `77f629f`; isolated `uv` environment, referenced SciTLDR-A sample, guided layer, T5S-M1..M3 / T5S-m1..m2 fixes) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI 0.7.4 sequential execution, 10/10 code cells, 112.2 s; isolated Python 3.12.12, torch 2.14.0+cu130, transformers 4.57.6, `cuda:0`; ROUGE-1/2/L 28.62 / 10.72 / 22.51 beside Lead-1 27.22 / 11.12 / 22.22 on the 20-item sample, verdict `sample-sanity`, 0 outputs stopped by `max_new_tokens`). That run used the CUDA path; the CPU path of the regenerated notebook has not been hosted-run. REL12 BYOD exercise (path-based and upload, `.txt` and `.csv` with references, a refused Latin-1 file) and the optional `NUM_BEAMS = 4` activity are pending on a hosted runtime, so the status stays Candidate (REL14). Promotion is not performed by the builder. `STATUS.md` now cites Notebook Specification 2.2.
