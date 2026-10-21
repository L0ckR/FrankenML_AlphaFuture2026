"""Compare explicit Drive file transfers with prior local inputs; no LLM calls."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def check(item, temporary):
    name = item['title']
    if Path(name).name != name:
        raise ValueError('Unexpected non-basename transfer')
    row = {key: item.get(key) for key in ('task', 'title', 'id', 'url', 'modified_time', 'local_path')}
    destination = temporary / (item['task'] + '_' + name)
    started = time.monotonic()
    try:
        if item.get('workspace_path'):
            destination.write_bytes(Path(item['workspace_path']).read_bytes())
        else:
            # The URL comes from the user's authorized Drive raw-file fetch.
            # No account key, local data or Authorization header is transmitted.
            request = urllib.request.Request(item['download_url'], headers={'User-Agent': 'FrankenML-data-audit/1.0'})
            with urllib.request.urlopen(request, timeout=45) as response, destination.open('wb') as target:
                for block in iter(lambda: response.read(1024 * 1024), b''):
                    target.write(block)
        row['downloaded_bytes'] = destination.stat().st_size
        row['expected_bytes'] = int(item['size'])
        row['download_sha256'] = digest(destination)
        row['local_sha256'] = digest(item['local_path'])
        row['size_matches_drive_metadata'] = row['downloaded_bytes'] == row['expected_bytes']
        row['bytes_unchanged'] = row['download_sha256'] == row['local_sha256']
        row['status'] = 'unchanged' if row['bytes_unchanged'] and row['size_matches_drive_metadata'] else 'changed_or_size_mismatch'
        if row['status'] == 'unchanged':
            destination.unlink()
        else:
            row['new_local_copy'] = str(destination)
    except Exception as error:
        row['status'] = 'error'
        row['error_type'] = type(error).__name__
        # Do not include exception text: it may contain an expiring transfer URL.
    row['elapsed_seconds'] = round(time.monotonic() - started, 3)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--transfers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    items = json.loads(args.transfers.read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: check(item, args.transfers.parent), items))
    report = {'checked_utc': datetime.now(timezone.utc).isoformat(),
              'source': 'Google Drive connector metadata and authorized complete raw-file transfers',
              'api_llm_calls': 0, 'training_runs': 0,
              'files_checked': len(results), 'all_unchanged': all(x['status'] == 'unchanged' for x in results),
              'results': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('checked_utc', 'files_checked', 'all_unchanged')}))
    for row in results:
        print(json.dumps({key: row.get(key) for key in ('task', 'title', 'status', 'downloaded_bytes', 'elapsed_seconds')}))
    return 0 if all(x['status'] != 'error' for x in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
