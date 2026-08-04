"""
Stress tests for the SCT QC mutex.

These tests are intended primarily for manual/local reproduction of
portalocker mutex problems reported when sct_run_batch runs many subjects in
parallel.

The tests deliberately separate:
  1. the mutex itself,
  2. heavy/thundering-herd contention,
  3. timeout-boundary behaviour,
  4. irregular "real batch" timing, and
  5. the real generate_qc() critical section.

Most tests are skipped by default. Enable them with environment variables.

Examples
--------

1. Fast mutex-only smoke test:

    SCT_QC_MUTEX_STRESS=1 \
    sct_testing testing/api/test_qc_mutex_stress.py::test_mutex_contention

2. Strong contention:

    SCT_QC_MUTEX_STRESS=1 \
    SCT_QC_MUTEX_WORKERS=32 \
    SCT_QC_MUTEX_ITERATIONS=100 \
    SCT_QC_MUTEX_HOLD=2 \
    sct_testing -o log_cli=true testing/api/test_qc_mutex_stress.py::test_mutex_contention

3. Timeout-boundary test:

    SCT_QC_MUTEX_STRESS=1 \
    SCT_QC_MUTEX_TIMEOUT=60 \
    SCT_QC_MUTEX_HOLD=65 \
    sct_testing -o log_cli=true testing/api/test_qc_mutex_stress.py::test_mutex_timeout_boundary

   This test EXPECTS contenders to time out. It is useful for verifying that
   the configured timeout is actually the wall-clock timeout being observed.

4. Thundering-herd test:

    SCT_QC_MUTEX_STRESS=1 \
    SCT_QC_MUTEX_WORKERS=32 \
    SCT_QC_MUTEX_HERD_ROUNDS=50 \
    SCT_QC_MUTEX_HERD_HOLD=2 \
    sct_testing testing/api/test_qc_mutex_stress.py::test_mutex_thundering_herd

5. Run against an existing/shared filesystem:

    SCT_QC_MUTEX_STRESS=1 \
    SCT_QC_MUTEX_PATH=/path/to/shared/qc \
    sct_testing testing/api/test_qc_mutex_stress.py::test_mutex_contention

   This is particularly important if the user's QC directory is on NFS,
   SMB/CIFS, SSHFS, or another non-local filesystem.

6. Real QC workload:

    SCT_QC_MUTEX_STRESS=1 \
    SCT_QC_MUTEX_WORKERS=16 \
    SCT_QC_MUTEX_SUBJECTS=267 \
    sct_testing -o log_cli=true testing/api/test_qc_mutex_stress.py::test_real_generate_qc

The instrumentation patches BoundedSemaphore.acquire/release, rather than
portalocker.Lock, because the SCT mutex implementation directly constructs a
portalocker.BoundedSemaphore.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import random
import socket
import statistics
import sys
import time
from pathlib import Path

import pytest
import portalocker

from spinalcordtoolbox.utils.fs import mutex


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENABLED = os.environ.get("SCT_QC_MUTEX_STRESS", "1") == "1"

WORKERS = int(os.environ.get("SCT_QC_MUTEX_WORKERS", "16"))
ITERATIONS = int(os.environ.get("SCT_QC_MUTEX_ITERATIONS", "100"))
SUBJECTS = int(os.environ.get("SCT_QC_MUTEX_SUBJECTS", "267"))

HOLD = float(os.environ.get("SCT_QC_MUTEX_HOLD", "0.1"))
HERD_HOLD = float(os.environ.get("SCT_QC_MUTEX_HERD_HOLD", "2"))
HERD_ROUNDS = int(os.environ.get("SCT_QC_MUTEX_HERD_ROUNDS", "20"))

TIMEOUT = float(os.environ.get("SCT_QC_MUTEX_TIMEOUT", "60"))
TIMEOUT_HOLD = float(os.environ.get("SCT_QC_MUTEX_HOLD", "65"))

# Optional directory on the filesystem under investigation.
# If unset, tests use pytest's local tmp_path.
SHARED_PATH = os.environ.get("SCT_QC_MUTEX_PATH")

# Set this to 1 to run the actual generate_qc stress test.
REAL_QC_ENABLED = os.environ.get("SCT_QC_REAL_QC", "0") == "1"


def _require_enabled():
    if not ENABLED:
        pytest.skip("Set SCT_QC_MUTEX_STRESS=1 to run manual mutex stress tests")


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

def _install_semaphore_instrumentation(events):
    """
    Instrument BoundedSemaphore.acquire/release in each worker.

    This is deliberately at the BoundedSemaphore level. SCT's mutex() calls
    semaphore.acquire() directly; patching portalocker.Lock would therefore
    miss the most useful timing information.
    """
    original_acquire = portalocker.BoundedSemaphore.acquire
    original_release = portalocker.BoundedSemaphore.release

    def instrumented_acquire(self, *args, **kwargs):
        request_time = time.monotonic()
        pid = os.getpid()
        hostname = socket.gethostname()

        try:
            result = original_acquire(self, *args, **kwargs)
        except Exception as exc:
            failure_time = time.monotonic()
            events.append({
                "event": "acquire_failed",
                "pid": pid,
                "hostname": hostname,
                "semaphore_name": getattr(self, "name", None),
                "request_time": request_time,
                "failure_time": failure_time,
                "duration": failure_time - request_time,
                "exception_type": type(exc).__name__,
                "exception": repr(exc),
            })
            raise

        acquired_time = time.monotonic()

        # Store the acquisition identity on the semaphore instance so release
        # can correlate the corresponding hold interval.
        self._sct_stress_record = {
            "pid": pid,
            "hostname": hostname,
            "semaphore_name": getattr(self, "name", None),
            "request_time": request_time,
            "acquired_time": acquired_time,
        }

        events.append({
            "event": "acquired",
            **self._sct_stress_record,
            "wait_time": acquired_time - request_time,
        })

        return result

    def instrumented_release(self, *args, **kwargs):
        released_time = time.monotonic()
        record = getattr(self, "_sct_stress_record", None)

        try:
            return original_release(self, *args, **kwargs)
        finally:
            if record is not None:
                events.append({
                    "event": "released",
                    "pid": record["pid"],
                    "hostname": record["hostname"],
                    "semaphore_name": record["semaphore_name"],
                    "request_time": record["request_time"],
                    "acquired_time": record["acquired_time"],
                    "released_time": released_time,
                    "hold_time": released_time - record["acquired_time"],
                })

    portalocker.BoundedSemaphore.acquire = instrumented_acquire
    portalocker.BoundedSemaphore.release = instrumented_release


def _worker_initializer(events):
    _install_semaphore_instrumentation(events)

    handler = logging.StreamHandler(stream=sys.stderr)
    logger = logging.getLogger("portalocker")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _summarize(events):
    acquired = [e for e in events if e["event"] == "acquired"]
    released = [e for e in events if e["event"] == "released"]
    failures = [e for e in events if e["event"] == "acquire_failed"]

    waits = [e["wait_time"] for e in acquired]
    holds = [e["hold_time"] for e in released]

    print("\n--- Mutex stress summary ---")
    print(f"acquisitions: {len(acquired)}")
    print(f"failed acquisitions: {len(failures)}")

    if waits:
        print(f"mean wait: {statistics.mean(waits):.3f}s")
        print(f"median wait: {statistics.median(waits):.3f}s")
        print(f"max wait: {max(waits):.3f}s")

    if holds:
        print(f"mean hold: {statistics.mean(holds):.3f}s")
        print(f"median hold: {statistics.median(holds):.3f}s")
        print(f"max hold: {max(holds):.3f}s")

    if failures:
        print("\n--- Acquisition failures ---")
        for failure in failures[:20]:
            print(
                f"pid={failure['pid']} "
                f"duration={failure['duration']:.3f}s "
                f"type={failure['exception_type']} "
                f"exception={failure['exception']}"
            )

        if len(failures) > 20:
            print(f"... {len(failures) - 20} additional failures omitted")

    return acquired, released, failures


def _write_dump(path, events, results=None):
    payload = {
        "environment": {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "portalocker_version": getattr(portalocker, "__version__", "unknown"),
            "python": sys.version,
            "workers": WORKERS,
            "iterations": ITERATIONS,
            "subjects": SUBJECTS,
            "hold": HOLD,
            "timeout": TIMEOUT,
            "timeout_hold": TIMEOUT_HOLD,
            "shared_path": SHARED_PATH,
        },
        "events": list(events),
        "results": results,
    }

    path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nFull event timeline: {path}")


# ---------------------------------------------------------------------------
# Worker functions
# ---------------------------------------------------------------------------

def _mutex_worker(args):
    """
    Repeatedly acquire the SCT mutex.

    The pre-lock delay creates irregular arrival times, approximating subjects
    reaching the QC step at different points in their processing.
    """
    mutex_name, iterations, hold, seed = args
    rng = random.Random(seed)

    results = []

    for i in range(iterations):
        # Keep this small by default. Increase it to model long/irregular
        # subject processing before the QC step.
        time.sleep(rng.uniform(0.0, 0.25))

        started = time.monotonic()
        error = None

        try:
            with mutex(mutex_name):
                acquired = time.monotonic()
                time.sleep(hold)
        except Exception as exc:
            acquired = None
            error = repr(exc)

        finished = time.monotonic()

        results.append({
            "iteration": i,
            "pid": os.getpid(),
            "started": started,
            "acquired": acquired,
            "finished": finished,
            "error": error,
        })

    return results


def _herd_worker(args):
    mutex_name, start_event, hold, rounds = args

    start_event.wait()

    results = []

    for round_number in range(rounds):
        started = time.monotonic()
        error = None

        try:
            with mutex(mutex_name):
                acquired = time.monotonic()
                time.sleep(hold)
        except Exception as exc:
            acquired = None
            error = repr(exc)

        finished = time.monotonic()

        results.append({
            "round": round_number,
            "pid": os.getpid(),
            "started": started,
            "acquired": acquired,
            "finished": finished,
            "error": error,
        })

    return results


def _timeout_holder(mutex_name, hold):
    with mutex(mutex_name):
        time.sleep(hold)
    return os.getpid()


def _timeout_contender(mutex_name):
    started = time.monotonic()

    try:
        with mutex(mutex_name):
            acquired = time.monotonic()
            return {
                "ok": True,
                "wait": acquired - started,
            }
    except Exception as exc:
        failed = time.monotonic()
        return {
            "ok": False,
            "duration": failed - started,
            "exception_type": type(exc).__name__,
            "exception": repr(exc),
        }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_mutex_contention(tmp_path):
    """
    High-contention mutex-only test.

    This deliberately removes generate_qc() from the equation. If this can
    reproduce AlreadyLocked, the problem is in the mutex/portalocker/
    filesystem layer rather than QC report generation.
    """
    _require_enabled()

    path = Path(SHARED_PATH) if SHARED_PATH else tmp_path
    path.mkdir(parents=True, exist_ok=True)

    path_id = hashlib.md5(str(path.resolve()).encode("utf-8")).hexdigest()
    mutex_name = f"sct-qc-stress-{path.name}-{path_id}"

    manager = multiprocessing.Manager()
    events = manager.list()

    tasks = [
        (mutex_name, ITERATIONS, HOLD, 1000 + i)
        for i in range(WORKERS)
    ]

    pool = multiprocessing.Pool(
        WORKERS,
        initializer=_worker_initializer,
        initargs=(events,),
    )

    try:
        results = pool.map(_mutex_worker, tasks)
    finally:
        pool.close()
        pool.join()

    _, _, failures = _summarize(list(events))

    dump = (
        path.parent / "qc_mutex_stress_timeline.json"
        if SHARED_PATH
        else tmp_path / "qc_mutex_stress_timeline.json"
    )
    _write_dump(dump, events, results)

    assert not failures, (
        f"{len(failures)} mutex acquisition(s) failed; "
        f"see {dump}"
    )


def test_mutex_timeout_boundary(tmp_path):
    """
    Controlled timeout test.

    A holder keeps the mutex for longer than TIMEOUT while another process
    tries to acquire it.

    This test EXPECTS the contender to fail. The useful measurement is how
    long it actually waits.

    If TIMEOUT=600 and the contender still fails substantially earlier than
    600 seconds, that is strong evidence that this is not an ordinary
    timeout/hold-time problem.
    """
    _require_enabled()

    if TIMEOUT_HOLD <= TIMEOUT:
        pytest.fail(
            "SCT_QC_MUTEX_HOLD must be greater than "
            "SCT_QC_MUTEX_TIMEOUT for this test"
        )

    path = Path(SHARED_PATH) if SHARED_PATH else tmp_path
    path.mkdir(parents=True, exist_ok=True)

    path_id = hashlib.md5(str(path.resolve()).encode("utf-8")).hexdigest()
    mutex_name = f"sct-qc-timeout-{path_id}"

    # Use separate processes so the holder definitely owns the inter-process
    # semaphore.
    holder = multiprocessing.Process(
        target=_timeout_holder,
        args=(mutex_name, TIMEOUT_HOLD),
    )
    holder.start()

    # Give the holder a moment to acquire the semaphore.
    time.sleep(1.0)

    # Use a small Pool for the contender so we can retrieve its result.
    contender_pool = multiprocessing.Pool(1)
    try:
        result = contender_pool.apply(_timeout_contender, (mutex_name,))
    finally:
        contender_pool.close()
        contender_pool.join()

    holder.join()

    print("\n--- Timeout-boundary result ---")
    print(json.dumps(result, indent=2))

    assert not result["ok"], (
        "Contender acquired the mutex unexpectedly; "
        "the holder may not have acquired it first."
    )

    print(
        f"configured timeout: {TIMEOUT:.3f}s\n"
        f"observed failure duration: {result['duration']:.3f}s"
    )

    # The test is intentionally not asserting exact equality because
    # portalocker retry scheduling and process startup add some variation.
    # A large discrepancy is the interesting result.
    if TIMEOUT >= 60:
        if result["duration"] < TIMEOUT * 0.8:
            pytest.fail(
                "Mutex failed substantially before its configured timeout. "
                "This is potentially evidence of an AlreadyLocked condition "
                "that is not governed by the configured timeout."
            )


def test_mutex_thundering_herd(tmp_path):
    """
    Repeatedly release a mutex into a large group of waiting processes.

    This is designed to expose starvation/unfairness and filesystem locking
    behaviour that may not appear when workers arrive at random times.
    """
    _require_enabled()

    path = Path(SHARED_PATH) if SHARED_PATH else tmp_path
    path.mkdir(parents=True, exist_ok=True)

    path_id = hashlib.md5(str(path.resolve()).encode("utf-8")).hexdigest()
    mutex_name = f"sct-qc-herd-{path_id}"

    manager = multiprocessing.Manager()
    events = manager.list()
    start_event = manager.Event()

    tasks = [
        (mutex_name, start_event, HERD_HOLD, HERD_ROUNDS)
        for _ in range(WORKERS)
    ]

    pool = multiprocessing.Pool(
        WORKERS,
        initializer=_worker_initializer,
        initargs=(events,),
    )

    try:
        async_result = pool.map_async(_herd_worker, tasks)
        time.sleep(1.0)
        start_event.set()
        results = async_result.get()
    finally:
        pool.close()
        pool.join()

    _, _, failures = _summarize(list(events))

    waits = [
        r["finished"] - r["started"]
        for worker in results
        for r in worker
        if r["acquired"] is not None
    ]

    if waits:
        print(
            f"\nend-to-end wait/hold max: {max(waits):.3f}s\n"
            f"end-to-end wait/hold median: {statistics.median(waits):.3f}s"
        )

    dump = (
        path.parent / "qc_mutex_herd_timeline.json"
        if SHARED_PATH
        else tmp_path / "qc_mutex_herd_timeline.json"
    )
    _write_dump(dump, events, results)

    assert not failures, (
        f"{len(failures)} acquisition(s) failed; see {dump}"
    )


@pytest.mark.skipif(
    not REAL_QC_ENABLED,
    reason="Set SCT_QC_REAL_QC=1 to run the real generate_qc stress test",
)
def test_real_generate_qc(tmp_path):
    """
    Stress the actual QC implementation using the same basic 16-worker /
    267-subject shape as the reported failure.

    This is intentionally opt-in because it is much more expensive than the
    mutex-only tests.
    """
    _require_enabled()

    import spinalcordtoolbox.reports.qc as qc
    from spinalcordtoolbox.utils.sys import sct_test_path

    path_qc = Path(SHARED_PATH) if SHARED_PATH else tmp_path / "qc_stress"
    path_qc.mkdir(parents=True, exist_ok=True)

    t2_image = sct_test_path("t2", "t2.nii.gz")
    t2_seg = sct_test_path("t2", "t2_seg-manual.nii.gz")

    def generate_worker(subject_index):
        # Randomized pre-QC delay approximates independent subjects reaching
        # the QC stage at different points in their processing.
        time.sleep(random.Random(subject_index).uniform(0, 10))

        try:
            qc.generate_qc(
                fname_in1=t2_image,
                fname_seg=t2_seg,
                path_qc=str(path_qc),
                process="sct_deepseg_gm",
                subject=f"subject_{subject_index:04d}",
            )
            return {"subject": subject_index, "error": None}
        except Exception as exc:
            return {
                "subject": subject_index,
                "error": repr(exc),
            }

    manager = multiprocessing.Manager()
    events = manager.list()

    pool = multiprocessing.Pool(
        WORKERS,
        initializer=_worker_initializer,
        initargs=(events,),
    )

    try:
        results = pool.map(generate_worker, range(SUBJECTS))
    finally:
        pool.close()
        pool.join()

    _, _, failures = _summarize(list(events))

    qc_errors = [r for r in results if r["error"]]

    dump = (
        path_qc.parent / "qc_real_generate_timeline.json"
        if SHARED_PATH
        else tmp_path / "qc_real_generate_timeline.json"
    )
    _write_dump(dump, events, results)

    print(f"\ngenerate_qc errors: {len(qc_errors)}")

    for result in qc_errors[:20]:
        print(
            f"subject={result['subject']} "
            f"error={result['error']}"
        )

    assert not failures, (
        f"{len(failures)} mutex acquisition(s) failed; see {dump}"
    )
    assert not qc_errors, (
        f"{len(qc_errors)} generate_qc call(s) failed; see {dump}"
    )
