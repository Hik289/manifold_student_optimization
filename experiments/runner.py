"""A small job queue: run the lines of job lists on GPUs (or the CPU), at most --per-gpu jobs per device at a time.

A job line is ``<out.json> <python module> <arguments>``; the runner calls ``python -m <module> <arguments> --out
<out.json>`` from the repository root and writes the output of the run to ``<out>.log``. Jobs whose ``out.json``
exists are skipped, so an interrupted queue can be restarted at any time; the job lists are re-read every round, so
lines can be appended while the queue runs.

    python experiments/runner.py experiments/jobs/main.txt --gpus 0,1 --per-gpu 4
    python experiments/runner.py experiments/jobs/planted.txt --gpus cpu --per-gpu 8
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(files):
    jobs = []
    for jf in files:
        for line in open(jf):
            line = line.strip()
            if line and not line.startswith('#'):
                out, *rest = line.split()
                jobs.append((os.path.join(ROOT, out), rest))
    return jobs


def alive(lock):
    try:
        os.kill(int(open(lock).read()), 0)
        return True
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('jobfiles', nargs='+')
    p.add_argument('--gpus', default='0', help="comma-separated GPU ids, or 'cpu'")
    p.add_argument('--per-gpu', type=int, default=4, help='concurrent jobs per device')
    p.add_argument('--threads', type=int, default=2, help='CPU threads per job')
    a = p.parse_args()
    devices = a.gpus.split(',')
    running = {}                                     # out -> (process, device)
    while True:
        for out, (pr, _) in list(running.items()):
            if pr.poll() is not None:
                del running[out]
                lock = out.replace('.json', '.lock')
                if os.path.exists(lock):
                    os.remove(lock)
        todo = [(o, r) for o, r in load(a.jobfiles)
                if not os.path.exists(o) and o not in running and not alive(o.replace('.json', '.lock'))]
        if not todo and not running:
            break
        for out, rest in todo:
            load_d = {dv: sum(1 for _, x in running.values() if x == dv) for dv in devices}
            dv = min(devices, key=lambda x: load_d[x])
            if load_d[dv] >= a.per_gpu:
                break
            os.makedirs(os.path.dirname(out), exist_ok=True)
            env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
            env['PYTHONPATH'] = os.path.join(ROOT, 'src') + os.pathsep + env.get('PYTHONPATH', '')
            extra = []
            if dv == 'cpu':
                env['CUDA_VISIBLE_DEVICES'] = ''
                if rest and rest[0].endswith('train_mfa'):
                    extra = ['--device', 'cpu']
            else:
                env['CUDA_VISIBLE_DEVICES'] = dv
            log = open(out.replace('.json', '.log'), 'w')
            cmd = [sys.executable, '-m'] + rest + extra + ['--out', out]
            pr = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            open(out.replace('.json', '.lock'), 'w').write(str(pr.pid))
            running[out] = (pr, dv)
            print(time.strftime('%H:%M:%S'), 'start', os.path.relpath(out, ROOT), 'on', dv, flush=True)
        time.sleep(20)
    print('all jobs done')


if __name__ == '__main__':
    main()
