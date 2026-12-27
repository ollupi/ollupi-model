"""Run one Q8_0 experiment from the patched Splash checkout, without concurrent Splash services."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys
import time

SCRIPTS = Path(__file__).resolve().parent


def ensure_idle(initial=False):
    for port in ([9931, 19938] if initial else [9931]):
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Another service is listening on {port}')
    engine = Path('build/splash').resolve()
    for command in sp.check_output(['ps', '-Ao', 'comm='], text=True).splitlines():
        if command.endswith('/splash') and (initial or Path(command).resolve() != engine):
            raise RuntimeError('Another Splash engine is running')
    if int(sp.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'])) >= 4:
        raise RuntimeError('Critical memory pressure')


def stop(process):
    if process and process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(10)
        except sp.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('python', type=Path)
    p.add_argument('model', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('action', choices=('auto', 'all', 'parity'))
    p.add_argument('--pairs', type=int, default=6)
    p.add_argument('--limit', type=int, default=96)
    p.add_argument('--group-task', action='store_true')
    args = p.parse_args()
    work = args.work.resolve()
    directory = work / args.action
    if directory.exists():
        p.error('Choose a new run directory')
    work.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *args: sys.exit(1))
    server = job = None
    try:
        ensure_idle(initial=True)
        if args.action == 'parity':
            cmd = [args.python, '-B', '-s', SCRIPTS/'logits.py', args.model, directory]
            dest = work/'logits.json'
        else:
            server = sp.Popen(['bash', SCRIPTS/'serve.sh', args.python, args.model, directory],
                              start_new_session=True, env=dict(os.environ, VERIFY=args.action))
            while not (directory/'mode').exists():
                if server.poll() is not None:
                    raise RuntimeError('Cannot start private server')
                time.sleep(.1)
            cmd = [sys.executable, '-u', SCRIPTS/'measure.py', directory, work/(args.action+'.jsonl'),
                   '--pairs', str(args.pairs), '--limit', str(args.limit)]
            if args.group_task:
                cmd.append('--group-task')
            dest = work/(args.action+'.log')
        with dest.open('x') as output:
            job = sp.Popen(cmd, start_new_session=True, stdout=output)
            while job.poll() is None:
                if server and server.poll() is not None:
                    raise RuntimeError('Server exited early')
                ensure_idle()
                time.sleep(1)
            if job.returncode:
                raise RuntimeError('Experiment incomplete')
    finally:
        stop(job)
        stop(server)


if __name__ == '__main__':
    main()
