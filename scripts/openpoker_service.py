"""Start, stop and inspect the Triplo OpenPoker client on Linux.

Linux counterpart of the release's Start-OpenPoker.ps1 / Stop-OpenPoker.ps1: same
arguments, same manifest (no credentials), same duplicate-client refusal.

    python -m scripts.openpoker_service start [--version v10|v9|v8] [--dry-run]
    python -m scripts.openpoker_service status
    python -m scripts.openpoker_service stop [--manifest RUN/manifest.json]

To keep it running (restart on crash, start at boot), use the systemd user service
instead: deploy/triplo-openpoker.service, then systemctl --user start|stop|status triplo-openpoker.

v10 runs the frozen release snapshot runs/releases/triplo-v10-f47e6c53: v9 plus
``--guard-price-cap 0.35`` (docs/TRIPLO-V9-FIXES.md); nothing else changes. v9 runs
runs/releases/triplo-v9-1f779705 with the live-name range book and larger-open table;
it is v10's rollback. ``--version v8`` is the older rollback: the v9 release and
checkpoint with all three v9 additions left out.

The API key comes from --key-file, else $OPEN_POKER_API_KEY, else
~/.config/triplo-openpoker/api-key (mode 0600); with none of them and a terminal it
is requested once and saved there. It is handed to the client by environment only.
"""
import argparse
import fcntl
import getpass
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOYMENTS = ROOT / 'runs' / 'deployments'
DEPLOY_V9 = DEPLOYMENTS / 'triplo-v9-20261130'
DEPLOY = {'v10': DEPLOYMENTS / 'triplo-v10-20261202', 'v9': DEPLOY_V9, 'v8': DEPLOY_V9}
RELEASES = {'v10': ROOT / 'runs/releases/triplo-v10-f47e6c53',
            'v9': ROOT / 'runs/releases/triplo-v9-1f779705', 'v8': ROOT / 'runs/releases/triplo-v9-1f779705'}
GUARD_PRICE_CAP = '0.35'
KEY_FILE = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')) / 'triplo-openpoker' / 'api-key'
MODULE = 'scripts.openpoker_client'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def clients():
    """Return (pid, argv) for every running OpenPoker client process."""
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / 'cmdline').read_bytes().split(b'\0')[:-1]
        except OSError:
            continue
        argv = [item.decode(errors='replace') for item in argv]
        if '-m' in argv and argv[argv.index('-m') + 1:argv.index('-m') + 2] == [MODULE]:
            found.append((int(entry.name), argv))
    return found


def build_manifest(args):
    release = (args.release or RELEASES[args.version]).resolve()
    python = args.python.absolute()  # never resolve: a venv's python is a symlink to the base interpreter
    checkpoint = args.checkpoint.resolve()
    stats = args.opponent_stats.resolve()
    table = release / 'artifacts' / 'large-open' / 'table-train-001.json'
    needed = [python, checkpoint, release / 'scripts' / 'openpoker_client.py']
    book = None
    if args.version in ('v9', 'v10'):
        book = args.profile_book.resolve()
        needed += [book, table]
    for path in needed:
        if not Path(path).exists():
            sys.exit(f'Missing: {path}')
    stats.parent.mkdir(parents=True, exist_ok=True)
    run_dir = (args.run_dir or DEPLOY[args.version] / f"{args.version}-lucy-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    if (run_dir / 'manifest.json').exists():
        sys.exit('Run directory already has a manifest; use a new directory.')
    arguments = ['-u', '-m', MODULE, '--checkpoint', str(checkpoint),
                 '--min-visits', '64', '--buy-in', '5000', '--auto-rebuy', '--fallback', 'equity-guarded-v5',
                 '--stack-press', '--deep-value', '--no-learned-postflop', '--river-solver',
                 '--defend-3bet', '--flop-peel', '--turn-defend', '--fish-exploit',
                 '--opponent-stats', str(stats), '--avoid-strong', 'leave', '--strong-bb100', '220',
                 '--min-weak', '3', '--max-strong', '1', '--idle-timeout', '300',
                 '--log', str(run_dir / 'session.jsonl'), '--trace', str(run_dir / 'trace.jsonl')]
    if args.version in ('v9', 'v10'):
        arguments += ['--opponent-ranges', str(book), '--postflop-guards', '--large-open-table', str(table)]
    if args.version == 'v10':
        arguments += ['--guard-price-cap', GUARD_PRICE_CAP, '--heads-up-guard']
    release_file = release / 'release.json'
    commit = json.loads(release_file.read_text(encoding='utf-8-sig'))['commit'] if release_file.exists() else None
    hashes = {str(path): sha256(path) for path in (checkpoint, book, table if book else None) if path}
    return {'version': args.version, 'source': str(release), 'commit': commit, 'python': str(python),
            'arguments': arguments, 'hashes': hashes, 'run_directory': str(run_dir),
            'created_utc': datetime.now(timezone.utc).isoformat()}


def preflight(manifest):
    """The interpreter must import the release's own poker package and its extras."""
    code = 'import poker, numpy, websockets, pokerkit; print(poker.__file__)'
    done = subprocess.run([manifest['python'], '-c', code], cwd=manifest['source'],
                          capture_output=True, text=True)
    if done.returncode:
        sys.exit('Python environment is incomplete (need the openpoker and river-solver extras):\n'
                 + done.stderr.strip())
    if not Path(done.stdout.strip()).resolve().is_relative_to(Path(manifest['source'])):
        sys.exit(f"The interpreter would import poker from {done.stdout.strip()}, not the release source.")


def api_key(key_file):
    if key_file is not None:
        return Path(key_file).read_text().strip()
    if os.environ.get('OPEN_POKER_API_KEY'):
        return os.environ['OPEN_POKER_API_KEY'].strip()
    if KEY_FILE.exists():
        return KEY_FILE.read_text().strip()
    if not sys.stdin.isatty():
        sys.exit(f'Set OPEN_POKER_API_KEY or put the key in {KEY_FILE} (mode 0600).')
    key = getpass.getpass('OpenPoker API key: ').strip()
    if not key:
        sys.exit('No key entered.')
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as handle:
        handle.write(key + '\n')
    print(f'Saved the key to {KEY_FILE} (mode 0600).')
    return key


def start(args):
    manifest = build_manifest(args)
    preflight(manifest)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    ROOT.joinpath('runs').mkdir(exist_ok=True)
    with open(ROOT / 'runs' / '.openpoker-launch.lock', 'w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit('Another OpenPoker launch is in progress.')
        running = clients()
        if running:
            sys.exit('OpenPoker client already running: ' + ', '.join(str(pid) for pid, _ in running)
                     + '. Run "stop" first; never run two clients on one account.')
        key = api_key(args.key_file)
        run_dir = Path(manifest['run_directory'])
        run_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OPEN_POKER_API_KEY=key)
        if args.foreground:
            # For systemd: become the client (same pid, systemd's signals reach it), logs still go to run_dir.
            manifest['launcher_pid'] = os.getpid()
            (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            print(f"Running Triplo {args.version} in the foreground, logs {run_dir}", flush=True)
            os.chdir(manifest['source'])
            for fd, name in ((1, 'stdout.log'), (2, 'stderr.log')):
                os.dup2(os.open(run_dir / name, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644), fd)
            os.execve(manifest['python'], [manifest['python']] + manifest['arguments'], env)
        # A Python launcher (not shell "&") leaves SIGINT enabled, so "stop" can shut the client down cleanly.
        # Run in its own systemd scope: otherwise the client lives in the launching terminal's or agent's
        # cgroup and is killed when that session ends. systemd-run --scope execs the command, so the pid stays.
        command = [manifest['python']] + manifest['arguments']
        if shutil.which('systemd-run'):
            unit = f"triplo-openpoker-{args.version}-{datetime.now():%Y%m%d-%H%M%S}"
            command = ['systemd-run', '--user', '--scope', '--quiet', f'--unit={unit}', '--'] + command
            manifest['systemd_scope'] = unit + '.scope'
        with open(run_dir / 'stdout.log', 'ab') as out, open(run_dir / 'stderr.log', 'ab') as err:
            process = subprocess.Popen(command, cwd=manifest['source'],
                                       env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                       start_new_session=True)
        manifest['launcher_pid'] = process.pid
        (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    time.sleep(3)
    if process.poll() is not None:
        sys.exit(f'Triplo exited immediately (code {process.returncode}). See {run_dir}/stderr.log')
    print(f"Started Triplo {args.version}, pid {process.pid}, logs {run_dir}")
    print('Confirm it joined: look for "ON" flags in stderr.log and accepted actions in session.jsonl.')


def owned(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8-sig'))
    log = str(Path(manifest['run_directory']) / 'session.jsonl')
    return manifest, [pid for pid, argv in clients() if '--log' in argv and argv[argv.index('--log') + 1] == log]


def latest_manifest():
    found = sorted(DEPLOYMENTS.glob('*/*/manifest.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in found:
        if owned(path)[1]:
            return path
    return found[0] if found else None


def stop(args):
    path = args.manifest or latest_manifest()
    if path is None:
        sys.exit('No manifest found; pass --manifest.')
    manifest, pids = owned(path)
    if not pids:
        print('No matching OpenPoker processes are running.')
        return
    for pid in pids:
        os.kill(pid, signal.SIGINT)  # clean shutdown: the client saves opponent stats on the way out
    for signum, wait in ((None, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if signum:
            for pid in owned(path)[1]:
                os.kill(pid, signum)
        deadline = time.time() + wait
        while time.time() < deadline and owned(path)[1]:
            time.sleep(0.5)
        if not owned(path)[1]:
            break
    left = owned(path)[1]
    print('Could not stop: ' + ', '.join(map(str, left)) if left else f"Stopped {manifest['version']} (pids {pids}).")


def status(args):
    running = clients()
    if not running:
        print('No OpenPoker client is running.')
    for pid, argv in running:
        log = argv[argv.index('--log') + 1] if '--log' in argv else '?'
        flags = [flag for flag in ('--opponent-ranges', '--postflop-guards', '--large-open-table') if flag in argv]
        version = 'v10' if '--guard-price-cap' in argv else 'v9' if flags else 'v8'
        print(f"pid {pid}: {version}  log {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('start')
    s.add_argument('--version', choices=['v10', 'v9', 'v8'], default='v10')
    s.add_argument('--release', type=Path, help='release snapshot (default: the one for --version)')
    s.add_argument('--python', type=Path, default=ROOT / '.venv/bin/python')
    s.add_argument('--checkpoint', type=Path, default=ROOT / 'runs/bot/pressure-fresh-001/base-guard.json')
    s.add_argument('--opponent-stats', type=Path, default=ROOT / 'runs/bot/opponent-stats.json')
    s.add_argument('--profile-book', type=Path, default=DEPLOY_V9 / 'live-ranges.json')
    s.add_argument('--run-dir', type=Path)
    s.add_argument('--key-file', type=Path)
    s.add_argument('--dry-run', action='store_true', help='validate paths, print the manifest, connect to nothing')
    s.add_argument('--foreground', action='store_true',
                   help='exec the client in place instead of detaching (used by the systemd service)')
    s.set_defaults(func=start)
    t = sub.add_parser('stop')
    t.add_argument('--manifest', type=Path)
    t.set_defaults(func=stop)
    sub.add_parser('status').set_defaults(func=status)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
