"""Read-only progress estimate: at most64KiB from existing CSV, never attach to the process."""
import csv
import io
import json
import time
from datetime import datetime
from .common import LIVE


def read_progress():
    path = LIVE/'stagea/batch_receipts.csv'
    with path.open('rb') as stream:
        header = stream.readline().decode()
        stream.seek(0,2)
        size = stream.tell()
        stream.seek(max(len(header.encode()),size-65536))
        if stream.tell() > len(header.encode()):
            stream.readline()  # Skip a partial first row.
        tail = stream.read(65536).decode(errors='replace')
    rows = list(csv.DictReader(io.StringIO(header+tail)))
    rows = [r for r in rows if r.get('optimizer_updates','').isdigit() and r.get('spatial_U') is not None]
    if not rows:
        raise SystemExit('No complete buffered receipt row yet')
    row = rows[-1]
    done = int(row['optimizer_updates'])
    now = time.time()
    observed = min(now,path.stat().st_mtime)
    log_age = max(0,now-observed)
    start = (LIVE/'stagea/TRAIN_schedule.npz').stat().st_mtime
    elapsed = now-start
    # A stopped process must not appear slower merely because its old CSV ages.
    reference_rate = (observed-start)/done
    remaining = max(0,(46500-done)*reference_rate-log_age)
    stale = log_age>120
    return dict(epoch=int(row['epoch']),step=int(row['step']),updates=done,total_updates=46500,
        progress_percent=round(100*done/46500,2),elapsed_hours=round(elapsed/3600,2),
        average_seconds_per_update=reference_rate,reference_seconds_per_update=reference_rate,
        estimated_remaining_hours=None if stale else round(remaining/3600,2),
        estimated_finish_local=None if stale else datetime.fromtimestamp(now+remaining).isoformat(timespec='minutes'),
        log_age_seconds=round(log_age,1),log_stale=stale,liveness='UNKNOWN_READ_ONLY_LOG_SNAPSHOT',
        rate_excludes_idle_time_after_last_log=True,ETA_not_reliable_if_log_stale=True,
        original_restart100_reference_seconds=46500*reference_rate,
        elapsed_seconds=elapsed, remaining_seconds=remaining, sampled_at_unix=now,
        process_attached=False, files_written=0)


def main():
    print(json.dumps(read_progress(),indent=2))


if __name__ == '__main__':
    main()
