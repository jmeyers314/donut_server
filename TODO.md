# TODO

Scratch list, arbitrary order.

- [ ] **Drop `ComponentReadingButler` once pipe_base is fixed** — it works
      around a bug in upstream `InMemoryLimitedButler.get`, which rebinds its
      `ref` argument to the stored composite (`(ref, handle) = entry`) and so
      drops the component: no component read works through upstream's class.
      ts_wep's corner task makes two from DM-57486 on (the band and visit
      info, off the first deferred raw handle), so the new ts_wep is what
      needs this. An older ts_wep makes none and never reaches it, so dropping
      support for old ts_wep does *not* make it removable.

      The trigger is the stack instead:
      `tests/test_component_reads.py::test_upstream_still_drops_the_component`
      starts failing once the pipe_base we run on fixes `get`. Then: delete
      the class from `coordinator.py`, point `build_quantum_context` back at
      `InMemoryLimitedButler`, drop the `StorageClass` import, and either
      delete `test_component_reads.py` or keep its component-read tests
      against the upstream class, as a check the fix stays fixed. Upstream
      report: not filed yet.

- [ ] **Rename `/ingest`** — it suggests `butler ingest-raws`, registering files
      into a repo, which is not what it does: it touches no registry and writes
      nothing. The in-memory butler it appears to name is built in `run_job`,
      which `/push` reaches too, so the name does not even distinguish the two
      paths. What it actually means is pixels by reference rather than by value,
      so `/pull` would be both accurate and symmetric with `/push`.

      Not just the route: `cmd: "ingest"` on the coordinator wire, `run_ingest`,
      and the `ingest_s` timing key, which the dashboard charts and job records
      may hold.

      `daq.ingested_exposures` is already done, renamed to
      `assembled_exposures` -- it assembles amp files into shared memory, which
      is true under any name the route ends up with, so it is deliberately not
      part of this rename.

- [ ] **A producer CLI for `/submit`** — deleting `donutTrigger.py` left no
      ergonomic way to submit one directory by hand; it is a `curl` with up to
      six optional JSON fields. Belongs in `donutClient.py` as a mode, which
      already has the token handling and the `-c`/`-C` override parsing.

      Also gone with it: the poll. Nothing needs it today, since the camera's
      hook counts sensors under its own `flock`, but pointing a producer at a
      directory that is still filling is the BTS scenario to remember.

- [x] **Make the calib backend exclusively butler** — the `files` backend,
      `DONUT_SERVER_CALIB_DIR` and the flat-tree loader are gone; calibs come
      from the input repo (`butler_inputs.py`), which `-b` now requires. The
      `raw/` half of the original item is split out below, since it is the
      producer path rather than a server backend.

- [ ] **Retire `raw/` and `DONUT_SERVER_RAW_DIR`** — the assembled-raw tree
      only the producer side reads: `client.resolve_from_files` and the
      `discover_exposures` loader behind `donutClient.py` without `--butler`,
      the coordinator's standalone smoke test (`coordinator.py` `__main__`),
      `test_client_discovery.py`, `test_exposure_codec.py`, and
      `test_refcat_store.py`'s corner-reach test. `tests/test_daq.py`'s
      bit-for-bit reference tree does not go with it, and needs somewhere to
      live either way. See the test-data item below.

- [ ] **Bulk calib resolution** — every prepare resolves the calibs again,
      with one `find_dataset` per (type, detector): 40 calls, ~0.26 s per
      exposure on production, the largest single cost in a prepare there
      (the refcat averaged ~0.09 s on the htm7 bench). One query per type, as
      the refcat side does, might cut it to tens of ms, but whether the butler
      can do a find-first calibration lookup at an instant in one query is
      unverified, and pipetask's own per-quantum
      path raises `NotImplementedError` for this task (see
      `butler_inputs._find`). Resolving on every prepare is not the thing to
      drop: it is what lets a chain edit take effect without a restart.

- [ ] **An output repo** — results go nowhere but the reply and
      `DONUT_SERVER_STAMP_DIR` today. If they should also land in a (likely
      networked) repo, make it its own setting, separate from the input repo:
      write in the deferred step after the reply, as the stamps are
      (`_run_deferred`), so a slow registry never adds to Zernike latency; and
      open and close a butler per write, for the same fork-safety reason as
      the input side. The output repo also needs the visit and detector
      records for the results' dataIds.

- [ ] **American spelling** — prose added since 2026-12-10 is American; the
      older comments, docstrings and docs are still British. One pass, like the
      `pathlib` item.

- [x] **Try other HTM shard levels for the refcat** — measured, with
      `--refcat-collection .../monster_20250219_aostrim_htm{5,6,7}` and the
      standalone prepare→push smoke test. Cold refcat prepare on the r_57
      field, `/repo/main` over GPFS with a PostgreSQL registry:

      | source | prepare | source shards | htm7 shards | rows |
      |---|---|---|---|---|
      | files htm5 | 1.84 s | 10 | 160 | 1 148 693 |
      | butler htm5 | 2.50 s | 10 | 160 | 1 148 693 |
      | butler htm6 | 1.83 s | 24 | 96 | 694 897 |
      | butler htm7 | **0.99 s** | 64 | 64 | 447 417 |

      Identical science in all four: 63 donut rows, the same per-detector
      counts, 28/28 groups fit.

      **HTM7 wins, and not for the reason predicted.** The expectation was that
      per-file read latency would dominate and that htm5's 6–9× fewer reads
      would carry it. What actually dominates is how many rows a level's
      envelope pulls in: level 7 tracks the `FIELD_RADIUS_DEG` circle 2.6×
      more tightly than level 5, so there is simply less catalog to read and
      rebuild — and no reshard at all.

      **The ranking does not depend on the filesystem**, which is worth stating
      because the numbers above cannot show it: all four are cold on one
      filesystem, and the standing caveat was that GPFS per-file latency
      inflates whatever reads more files. So the same loads were repeated with
      the page cache hot, three trials each, which removes I/O:

      | source | warm load | rows | rate |
      |---|---|---|---|
      | files htm5 | 1.18–1.30 s | 1 148 693 | ~930 krow/s |
      | butler htm5 | 2.07–2.12 s | 1 148 693 | ~550 krow/s |
      | butler htm6 | 1.34–1.48 s | 694 897 | ~500 krow/s |
      | butler htm7 | 0.69–0.79 s | 447 417 | ~570 krow/s |

      htm7 still wins at the limit of infinitely fast storage, so no storage
      upgrade can reverse the order. The cold-minus-warm gap is the I/O term:
      ~0.6 s over 10 files for the files tree (~60 ms each, the per-file
      latency the earlier estimate was about) against ~0.26 s over 64 datasets
      plus the registry query for htm7 — so faster storage *widens* htm7's
      lead rather than closing it.

      What is still machine-dependent is the absolute cost, and one asymmetry
      inside it: the files path is the most CPU-efficient per row (~930 against
      ~570 krow/s — astropy parse plus column assignment beats `butler.get`
      plus a deep-copied subset), it simply reads 2.6× more rows than it needs.
      A machine where parse is much cheaper therefore shrinks the margin, which
      is the likely explanation for the ~0.5–0.7 s this file's acceptance
      criteria record for the files path on other hardware. It would have to
      make 700k surplus rows nearly free to change the answer.

      Decided: **htm7 only**, on the production bench (2026-12-10, 9
      exposures, butler calibs): refcat 0.84 s a sequence at htm7 against 1.97 s
      for the files tree, 2.10 s at htm6 and 3.09 s at htm5, with identical
      donuts. The files backend, the reshard and level discovery are gone; the
      catalog is the task config's `connections.refCat`, defaulting to
      `the_monster_20250219_aos_trim`, found through the input search path.
      The 50 ms/dataId trap still matters: at level 7 a pointing is 64 shards,
      so bulk ref resolution is what keeps this fast. See `Reference Catalog
      Storage.md` for the storage-format measurements, whose GPFS caveats
      still stand for everything there.

- [x] **Get ref cat from the butler too** — now the only source; see the item
      above.

- [ ] **Export the trimmed refcat with a blitz repo** —
      `scripts/export_blitz_repo.py` exports `the_monster_20250219` shards
      within 1.85° of its visits, short of the service's 2.0°
      `FIELD_RADIUS_DEG`, and not the trimmed catalog the service reads by
      default. A repo built from one therefore needs the whole-sky
      `the_monster_20250219_aos_trim` collection imported separately and
      chained in; exporting the visits' share of that instead, out to 2.0°,
      would make a blitz repo enough on its own.

- [ ] **`_PREPARE_COMMANDS` is never pruned** — deliberately, since a key's
      command is what a push-time reload rebuilds from. But every exposure is
      a new key (its `calib_time` is in it), and at htm7 a key holds 64 shard
      ids, so a 30 s cadence adds ~13 MB a day to a long-lived coordinator.
      Pruning commands whose jobs are finished would bound it.

- [ ] **Say which paths replay substitution covers** — the `EMUIMAGE` marker
      gates substitution inside `replay.substituted_headers`, which only the
      DAQ-directory paths reach: `/prepare` via `coordinator.resolve_exposure`,
      and the file-based `/ingest` via `run_ingest`. `/push` never consults
      `replay` at all — `run_push` rebuilds exposures from the producer's
      encoded meta blobs, and the producer reads the assembled `raw/` tree via
      `client.resolve_from_files`, where there is no marker to read.

      Defensible as it stands: the two trees are different formats and only the
      DAQ one carries the emulator's breadcrumb. The problem is that nothing
      says so. `replay.py` presents the marker as *the* switch without naming
      which paths it switches, so "production goes through replay" is true of
      two entry points and false of the third. Write the scope down, and decide
      whether a `/push` of replayed pixels should be rejected rather than
      silently left unsubstituted.

      Interacts with the `raw/` item above, which deletes `raw/` and
      `resolve_from_files` — the push producer path is what makes this
      asymmetric in the first place.

- [ ] **Numpy docstrings throughout** — one file at a time, deliberately, so
      each pass doubles as a review of the file it touches. Done: `protocol.py`
      (`0b4892f`), `exposure_codec.py` (`36e838f`), `daq.py`,
      `clamp_threads.py`, `tmpfs.py`, and `replay.py`.

      The review half keeps paying: `daq.py` turned up a slot check that could
      never fire, a comment claiming a `BufferError` guard that does not
      exist, and two unguarded `None`s in `resolve_exposure_dir`. `tmpfs.py`
      turned up a redundant `require_free` wrapper, now gone: its one caller
      raises from `shortfall` itself, which drops the injected exception type
      and the `what` string that existed only to be formatted.

- [ ] **Pre-commit checks** — configured but deliberately *not* installed as a
      git hook; run by hand per file as each is brought into compliance:

          env -u PYTHONPATH -u MYPYPATH pre-commit run --files <paths>

      Fully compliant so far — license, `ruff check`, `ruff format`, `mypy`:
      `protocol.py`, `exposure_codec.py`, `daq.py`, `clamp_threads.py`,
      `tmpfs.py`, `endpoint.py`, `imgtypes.py`, `replay.py`, and
      `test_protocol.py`, `test_exposure_codec.py`, `test_daq.py`,
      `test_tmpfs.py`, `test_replay.py`, `test_component_reads.py`.

      Three gotchas. The hook's `mypy` runs in its own virtualenv, so afw and
      numpy become `Any` and it is the weaker check — run the environment's
      own too, which is what caught `daq.py`'s `int | None` findings. And
      `disallow_untyped_defs` covers the tests: annotate rather than exempt,
      as `test_exposure_codec.py` does.

      Third: compliance does not stay bought. Editing an already-compliant
      file can take it back out — a hand-split f-string in `daq.py` was
      rejoined onto one line by `ruff format`, since the repo's limit is 110
      and only docstrings and comments are held to 79. Re-run the hooks on
      any compliant file you touch, not just on the one being converted.

- [ ] **License headers** — `insert-license` adds them. Done for the files
      listed above; the rest of the sources don't have them yet, and one pass
      will do the remainder when we're ready.

- [ ] **Curate the test data trees** — what the tests read today is whatever
      happens to be on disk, and the overlap they depend on is a coincidence.
      Of ten exposure directories in `$DONUT_SERVER_REPLAY_DIR`, exactly one
      (`MC_O_20260713_000550`, visit `2026071300550`) is also present
      assembled in `$DONUT_SERVER_RAW_DIR`, so all sixteen `test_daq.py` tests
      hang on that single pairing. Five of the six reference visits, about
      4.2 GB of the 5.1 GB tree, are unused by it.

      The failure mode is silent: `_find_paired_exposure` searches for *any*
      pairing and `pytestmark` skips the module when there is none, so
      regenerating `raw/` with a different visit selection makes the whole
      reference comparison vanish while the suite still reports green. A named
      expected exposure, asserted rather than searched for, would fix that.

      A minimal curated set is one exposure in both forms, ~230 MB against
      6.3 GB today. If the variety is to mean anything, make it deliberate:
      the replay tree happens to hold `cwfs`, `acq`, `science` and `dark`
      across four filters, and nothing reference-checks any of them but the
      one. The calib tests now need `DONUT_SERVER_INPUT_BUTLER` and skip
      without it, so a small repo belongs in the same set.

- [ ] **`pathlib` instead of `os.path`** — repo-wide, in one pass rather than
      file by file, since half-converted path handling is worse than either.

- [ ] **Simplify the docs and comments** — `README.md` and `Rubin Wavefront
      Estimation Service.md` are both far too complicated right now. Probably
      a lot of the code comments too: several carry measurement logs and
      rationale that have outlived the decision they justified.

- [ ] **Audit for other simplifications** — open-ended sweep, in the spirit of
      the item above.

- [ ] **Investigate Server Side Events (SSE) for dashboard.**

- [ ] **Rethink where the config should live.**  Also nproc.  Maybe default in the
      dashboard followed by http overrides?

- [ ] **Skip-type frames with an unknown filter fail instead of skipping** —
      `/submit` checks `SKIP_IMGTYPES` only after the resolve returns, but
      `daq.resolve_exposure_dir` rejects an unknown filter while building its
      result (`client._check_known_filter`). So a DARK/BIAS/FLAT taken with no
      filter in the beam comes back as a 400 "no calibs for" rather than a 200
      `SKIPPED`. Likely rare, since calibration frames usually have a filter
      in. Fix by not applying the filter check to skip types in the resolve;
      a forced (`any_imgtype`) one would then fail later, at the calib load.

- [ ] **Skip `IMGTYPE UNKNOWN`?** — the summit's deliberate test image
      (MC_C_20261212_000001: `UNKNOWN`, filter `NONE`, no pointing or
      telemetry) went through the hook and the resolve's consistency checks
      and then 400'd on the filter. Correct, but it reads as an error in the
      `_donut.log`. If test images like it are routine, adding `UNKNOWN` to
      `SKIP_IMGTYPES` would make them `SKIPPED` instead.
