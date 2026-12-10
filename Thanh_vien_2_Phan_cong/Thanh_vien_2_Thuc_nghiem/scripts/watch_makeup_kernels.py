"""Background watcher for Kaggle makeup kernels (ds101-markov-makeup-1..5).

Uses parallel status checks (`ThreadPoolExecutor`) and an adaptive
polling interval (`25s` while `pending_push` queue is non-empty,
switching to `90s` once all kernels are active) to minimize handoff
latency when respecting Kaggle's 5-CPU-batch-session limit.
"""

# 1. Standard library imports
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
import subprocess
import sys
import time


SLUGS_INITIAL = [
    "kienvo134/ds101-markov-makeup-1",
    "kienvo134/ds101-markov-makeup-2",
    "kienvo134/ds101-markov-makeup-3",
    "kienvo134/ds101-markov-makeup-4",
]
MAKEUP_5_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "kaggle",
    "makeup_staging",
    "makeup_5",
)
PENDING_QUEUE = [
    ("kienvo134/ds101-markov-makeup-5", MAKEUP_5_DIR),
]
TERMINAL_OK = "COMPLETE"
TERMINAL_STATES = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED")
PENDING_INTERVAL_SEC = 25
INTERVAL_SEC = 90
MAX_QUEUE_WAIT_SEC = 1200
MAX_WAIT_SEC = 5400


def parse_status(raw_out: str) -> str:
    """Extract KernelWorkerStatus token from `kaggle kernels status`."""
    for marker in (
        "COMPLETE",
        "RUNNING",
        "QUEUED",
        "CANCEL_ACKNOWLEDGED",
        "CANCEL_REQUESTED",
        "ERROR",
    ):
        if marker in raw_out:
            return marker
    return "UNKNOWN"


def check_status(slug: str) -> str:
    """Query status with transient backoff; raise on hard auth/404 errors."""
    backoff = 5
    for attempt in range(4):
        try:
            proc = subprocess.run(
                ["kaggle", "kernels", "status", slug],
                capture_output=True,
                text=True,
                timeout=60,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode == 0:
                return parse_status(combined)
            if any(code in combined for code in ("401", "403", "404")):
                raise RuntimeError(f"Hard error on {slug}: {combined.strip()}")
        except subprocess.TimeoutExpired:
            pass
        if attempt < 3:
            time.sleep(backoff)
            backoff *= 2
    return "TRANSIENT_ERR"


def check_statuses_parallel(slugs: list) -> dict:
    """Query all kernel statuses concurrently via ThreadPoolExecutor."""
    with ThreadPoolExecutor(max_workers=max(1, len(slugs))) as pool:
        results = list(pool.map(check_status, slugs))
    return {
        slug.split("/")[-1]: state
        for slug, state in zip(slugs, results)
    }


def push_queued_kernel(slug: str, kernel_dir: str) -> bool:
    """Push one queued kernel after slot release with short retries."""
    for attempt in range(3):
        proc = subprocess.run(
            ["kaggle", "kernels", "push", "-p", kernel_dir],
            capture_output=True,
            text=True,
            timeout=90,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        print(f"[PUSH {slug.split('/')[-1]} attempt {attempt + 1}] "
              f"{out.strip()}", flush=True)
        if proc.returncode == 0 and "successfully pushed" in out:
            return True
        if "Maximum batch CPU session count" in out and attempt < 2:
            time.sleep(10)
            continue
        if any(code in out for code in ("401", "403", "404")):
            raise RuntimeError(f"Hard push error on {slug}: {out.strip()}")
    return False


def main() -> int:
    """Poll makeup kernels in parallel until all reach terminal state."""
    pid = os.getpid()
    t0 = time.time()
    queued_since = {}
    monitored = list(SLUGS_INITIAL)
    pending = list(PENDING_QUEUE)
    released_triggers = set()

    while True:
        elapsed = time.time() - t0
        statuses = check_statuses_parallel(monitored)

        for slug in monitored:
            name = slug.split("/")[-1]
            st = statuses[name]
            if st == "QUEUED":
                queued_since.setdefault(slug, time.time())
                if time.time() - queued_since[slug] > MAX_QUEUE_WAIT_SEC:
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] PID={pid} "
                        f"QUEUE_TIMEOUT on {slug}: {statuses}",
                        flush=True,
                    )
                    return 2
            else:
                queued_since.pop(slug, None)

        fresh_done = [
            name for name, st in statuses.items()
            if st in TERMINAL_STATES and name not in released_triggers
        ]
        while pending and fresh_done:
            trigger_name = fresh_done.pop(0)
            released_triggers.add(trigger_name)
            next_slug, next_dir = pending.pop(0)
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] PID={pid} "
                f"Slot opened by {trigger_name}; buffering 8s then pushing "
                f"{next_slug.split('/')[-1]}...",
                flush=True,
            )
            time.sleep(8)
            if not push_queued_kernel(next_slug, next_dir):
                print(f"ERROR: Failed to push {next_slug}.", flush=True)
                return 3
            monitored.append(next_slug)
            time.sleep(3)
            statuses[next_slug.split("/")[-1]] = check_status(next_slug)

        cur_interval = PENDING_INTERVAL_SEC if pending else INTERVAL_SEC
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{now_str}] PID={pid} elapsed={int(elapsed)}s "
            f"pending={len(pending)} states={statuses} "
            f"next_check={cur_interval}s",
            flush=True,
        )

        if not pending and all(v in TERMINAL_STATES for v in statuses.values()):
            time.sleep(5)
            final = check_statuses_parallel(monitored)
            print(f"FINAL_STATES: {final}", flush=True)
            all_ok = all(v == TERMINAL_OK for v in final.values())
            return 0 if all_ok else 1

        if elapsed >= MAX_WAIT_SEC:
            final = check_statuses_parallel(monitored)
            print(f"MAX_WAIT_FINAL_CHECK: {final}", flush=True)
            if not pending and all(v == TERMINAL_OK for v in final.values()):
                return 0
            return 4

        time.sleep(cur_interval)


if __name__ == "__main__":
    sys.exit(main())
