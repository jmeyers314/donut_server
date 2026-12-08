# TODO

Scratch list, arbitrary order.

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

- [ ] **Make the calib backend exclusively butler** — drop `raw/` and `calib/`
      and the `files` backend with them: `DONUT_SERVER_CALIB_DIR`,
      `DONUT_SERVER_RAW_DIR`, and the flat-tree loader. Now unblocked by having
      scripts and procedures for extracting just the parts of a repo we need.

      Removes the two-backends-must-agree burden, and with it the flat tree's
      inability to answer the question production actually asks: *which* calib
      was valid when this exposure was taken.

      `DONUT_SERVER_RAW_DIR` has two unrelated consumers, and this only
      removes one. The producer path (`client.resolve_from_files` and the
      `discover_exposures`/`resolve_exposure` loader) goes with the `files`
      backend; `tests/test_daq.py`'s bit-for-bit reference tree does not, and
      needs somewhere to live either way. See the test-data item below.

- [ ] **Try other HTM shard levels for the refcat** — if HTM7 is not worse than
      HTM5, we can use it more directly and skip the reshard-at-prepare step.
      **More thoughts to come on this one** — recorded here only so it is not
      lost.

- [ ] **Get ref cat from the butler too**

- [ ] **Numpy docstrings throughout** — one file at a time, deliberately, so
      each pass doubles as a review of the file it touches. Done: `protocol.py`
      (`0b4892f`), `exposure_codec.py` (`36e838f`), `daq.py` and
      `clamp_threads.py`.

      The review half keeps paying: `daq.py` turned up a slot check that could
      never fire, a comment claiming a `BufferError` guard that does not
      exist, and two unguarded `None`s in `resolve_exposure_dir`.

- [ ] **Pre-commit checks** — configured but deliberately *not* installed as a
      git hook; run by hand per file as each is brought into compliance:

          env -u PYTHONPATH -u MYPYPATH pre-commit run --files <paths>

      Fully compliant so far — license, `ruff check`, `ruff format`, `mypy`:
      `protocol.py`, `exposure_codec.py`, `daq.py`, `clamp_threads.py`, and
      `test_protocol.py`, `test_exposure_codec.py`, `test_daq.py`.

      Two gotchas. The hook's `mypy` runs in its own virtualenv, so afw and
      numpy become `Any` and it is the weaker check — run the environment's
      own too, which is what caught `daq.py`'s `int | None` findings. And
      `disallow_untyped_defs` covers the tests: annotate rather than exempt,
      as `test_exposure_codec.py` does.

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
      one. `test_calib_backend_butler.py` skips ten-plus tests for want of
      `DONUT_SERVER_BUTLER_REPO`, which the butler-only item above will make
      mandatory, so that belongs in the same set.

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
