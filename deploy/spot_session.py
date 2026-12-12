"""Guided one-command Spot session (spec section 11): tag, end, start, then the eight arms, detached.

`python main.py` with no arguments runs `main()`; `python main.py --spot_sim` runs it against the sim.
The session connects without the lease, so the operator drives with the tablet during setup. Poses
are saved in the AprilTag's frame, so start and end survive reboots: every session re-detects the tag.

The arms run one after another under a detached runner, `python -m deploy.spot_session --run ROOT`,
which records each arm's status and run directories in `ROOT/session.json`.
"""
import datetime
import glob
import json
import math
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

from envs.spot_mapless import RunFrame, _is_link_loss, wait_for_link

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ('phys_grid', 'phys', 'ipp', 'geo', 'sharsa', 'dual', 'ntfields', 'geo_grid')
ARM_FLAGS = {
    'sharsa': ['--agent=agents/sharsa.py'],
    'dual': [
        '--agent=agents/sharsa_dual.py', '--agent.rep_type=bilinear', '--agent.goalrep_dim=256',
        '--agent.rep_expectile=0.9', '--agent.rep_w=1.0',
    ],
    'phys_grid': [
        '--agent=agents/sharsa.py', '--agent.w_fk=1.0', '--agent.viscous_scale=0.01', '--agent.num_walks=10',
        '--agent.fk_kappa=15.0', '--agent.grid_target=True',
    ],
    'phys': [
        '--agent=agents/sharsa.py', '--agent.w_fk=1.0', '--agent.viscous_scale=0.01', '--agent.num_walks=10',
        '--agent.fk_kappa=15.0',
    ],
    'geo': [
        '--agent=agents/sharsa_geodesic.py', '--agent.use_anisotropic=False', '--agent.w_geo=1.0',
        '--agent.kappa=16.7', '--agent.use_fk_loss=False', '--agent.basic_smoothing=False', '--agent.cost_dims=2',
    ],
    'geo_grid': [
        '--agent=agents/sharsa_geodesic.py', '--agent.use_anisotropic=False', '--agent.w_geo=1.0',
        '--agent.kappa=16.7', '--agent.use_fk_loss=False', '--agent.basic_smoothing=False', '--agent.cost_dims=2',
        '--agent.grid_target=True', '--agent.grid_res=0.25',
    ],
    'ntfields': ['--agent=agents/ntfields.py'],
    'ipp': ['--agent=agents/ipp.py'],
}  # fmt: skip
WARMUP_STEPS = 1000
POSE_JUMP_EXIT = 3  # main.py exits with this when the run frame is lost; retrying could not recover it
RETRIES = 3  # resumes of an arm that exits non-zero without progressing (an SDK or network error) before the next arm
COMMON_FLAGS = [
    f'--warmup_steps={WARMUP_STEPS}', '--save_interval=1000', '--log_interval=250', '--max_episode_steps=300',
    '--buffer_size=200000', '--seed=1', '--env_name=spot-ab-v0', '--explore_p=0.2',
    '--agent.gc_negative=True', '--agent.value_loss_type=squared', '--agent.subgoal_steps=10',
    '--agent.batch_size=256',
]  # fmt: skip

# Sim: a fake tag at the old grid's waypoint_0, facing +x. End defaults near waypoint_17; start is
# 0.5 m in front of the tag. Both are grid-frame poses.
SIM_TAG = (1.77, 0.085, 0.0)
SIM_END = (5.27, 5.71, 0.0)
SIM_START = (SIM_TAG[0] + 0.5, SIM_TAG[1], 0.0)

# Empty-floor walking warm start (spec section 10): shared by every arm and kept across fresh sessions.
WALK_DIR = 'walk_pretrain'
WALK_STEPS = 10000
WALK_FLAGS = [
    '--agent=agents/sharsa.py', '--env_name=spot-walk-v0', f'--offline_steps={WALK_STEPS}',
    f'--save_interval={WALK_STEPS}', '--log_interval=1000', '--eval_interval=0', '--seed=1',
    '--agent.gc_negative=True', '--agent.value_loss_type=squared', '--agent.subgoal_steps=10', '--agent.batch_size=256',
]  # fmt: skip

NOT_DETECTED = 'AprilTag not detected. Move Spot so the tag is in view and press Enter to retry.'


def load_session(path):
    with open(path) as f:
        return json.load(f)


def save_session(path, session):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(session, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # the runner and a resuming session never read a half-written file


def tag_frame(client, session, print_fn=print):
    """The tag frame now: the tag re-detected in the vision frame, else the pose the session stored."""
    found = client.detect_fiducial(session['tag_id'])
    if found is not None:
        print_fn(f'tag {found[0]} detected at {found[1]} (vision frame)')
        return RunFrame(found[1])
    print_fn(f'tag {session["tag_id"]} not in view: using the session pose {session["tag_pose"]}')
    return RunFrame(session['tag_pose'])


class SimSessionClient:
    """The sim's stand-in for the robot during setup: the tag is always seen at SIM_TAG."""

    def detect_fiducial(self, tag_id=None):
        return 0, SIM_TAG


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except (OSError, TypeError):
        return False
    try:  # after a reboot the saved pid can belong to an unrelated process: only a runner counts
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return b'spot_session' in f.read()
    except OSError:  # no /proc (macOS): trust the signal check
        return True


def _complete(run_dir, step):
    """None when the step's params, buffer, sampler and progress all load, else why not.

    Params may be absent in warmup, when a run saved before its agent existed: that holds only while no
    params file exists at this step or earlier.
    """
    name = lambda kind, ext: os.path.join(run_dir, f'{kind}_{step}.{ext}')  # noqa: E731
    try:
        if os.path.exists(name('params', 'pkl')):
            with open(name('params', 'pkl'), 'rb') as f:
                pickle.load(f)
        elif any(int(p.rsplit('_', 1)[1][:-4]) <= step for p in glob.glob(os.path.join(run_dir, 'params_*.pkl'))):
            return f'params_{step}.pkl is missing'
        with zipfile.ZipFile(name('buffer', 'npz')) as z:
            bad = z.testzip()
        if bad is not None:
            return f'buffer_{step}.npz is corrupt ({bad})'
        np.load(name('buffer', 'npz')).close()
        for kind in ('sampler', 'progress'):
            with open(name(kind, 'json')) as f:
                json.load(f)
    except Exception as exc:  # noqa: BLE001 - any unreadable file means an incomplete checkpoint
        return f'{type(exc).__name__}: {exc}'
    return None


def clean_tmp(root, arm, print_fn=print):
    """Delete the arm's `*.tmp` files: our own writes that a power cut left half done."""
    for path in glob.glob(os.path.join(root, 'runs', arm, '**', '*.tmp'), recursive=True):
        print_fn(f'{arm}: removing leftover {path}')
        os.remove(path)


def latest_checkpoint(root, arm, print_fn=print):
    """(run_dir, step) of the arm's newest complete checkpoint, or None. Damaged sets are skipped and reported."""
    found = []
    for path in glob.glob(os.path.join(root, 'runs', arm, '**', 'buffer_*.npz'), recursive=True):
        m = re.fullmatch(r'buffer_(\d+)\.npz', os.path.basename(path))
        if m:
            found.append((int(m.group(1)), os.path.dirname(path)))
    for step, run_dir in sorted(found, reverse=True):
        why = _complete(run_dir, step)
        if why is None:
            return run_dir, step
        print_fn(f'{arm}: skipping checkpoint {step} in {run_dir}: {why}')
    return None


def walk_checkpoint(root):
    """(run_dir, step) of the highest `params_*.pkl` under `root/walk_pretrain`, or None."""
    found = []
    for path in glob.glob(os.path.join(root, WALK_DIR, '**', 'params_*.pkl'), recursive=True):
        m = re.fullmatch(r'params_(\d+)\.pkl', os.path.basename(path))
        if m:
            found.append((int(m.group(1)), os.path.dirname(path)))
    if not found:
        return None
    step, run_dir = max(found)
    return run_dir, step


def pretrain_walk(root, run=subprocess.run, print_fn=print):
    """Generate empty-floor walking data and train sharsa offline on it, into `root/walk_pretrain`."""
    data, runs = os.path.join(root, WALK_DIR, 'data'), os.path.join(root, WALK_DIR, 'runs')
    for cmd in (
        [sys.executable, '-m', 'deploy.gen_walk_data', f'--out_dir={data}'],
        [sys.executable, 'main.py', f'--dataset_dir={data}', f'--save_dir={runs}', '--run_group=walk_pretrain',
         *WALK_FLAGS],
    ):  # fmt: skip
        print_fn(f'=== {" ".join(cmd)}', flush=True)
        run(cmd, cwd=REPO, check=True)


def offer_walk_pretrain(root, input_fn=input, print_fn=print, pretrain_fn=pretrain_walk):
    """If no walking warm start exists, offer to create it. The arms start cold when it is skipped."""
    if walk_checkpoint(root) is not None:
        print_fn(f'Walking warm start: {walk_checkpoint(root)[0]}')
        return
    print_fn('No walking warm start exists: every arm would start from a robot that cannot walk to a goal yet.')
    answer = ''
    while answer not in ('c', 's'):
        answer = input_fn('[c]reate now (about 15 min on the Jetson, longer on a CPU) / [s]kip: ').strip().lower()[:1]
    if answer == 'c':
        pretrain_fn(root, print_fn=print_fn)
        assert walk_checkpoint(root) is not None, f'the walking pretrain wrote no checkpoint under {root}/{WALK_DIR}'


def missing_warm_start(session):
    """Why the session's recorded warm start cannot be used, or None. A session without the key is cold."""
    path = session.get('warm_start')
    if path is None or os.path.exists(path):
        return None
    return (f'This session was started with the walking warm start {path}, which no longer exists. Restore it, '
            'or start a new session; resuming without it would run the arms unfrozen.')


def arm_command(root, arm, hostname, online_steps, restore=None, warm_start=None):
    cmd = [
        sys.executable, 'main.py', '--mapless', '--goal_mode=ab',
        f'--session_path={os.path.join(root, "session.json")}', f'--robot_hostname={hostname}',
        f'--save_dir={os.path.join(root, "runs", arm)}', f'--run_group=spot_session_{arm}',
        f'--online_steps={online_steps}', '--async_updates=True', ARM_FLAGS[arm][0], *COMMON_FLAGS, *ARM_FLAGS[arm][1:],
    ]  # fmt: skip  (absl needs --agent= before any --agent.x)
    if restore is not None:
        cmd += [f'--restore_path={restore[0]}', f'--restore_epoch={restore[1]}']
    if warm_start is not None:  # main.py applies it only while the arm has no params of its own; frozen either way
        epoch = re.fullmatch(r'params_(\d+)\.pkl', os.path.basename(warm_start)).group(1)
        cmd += [f'--warm_start_path={os.path.dirname(warm_start)}', f'--warm_start_epoch={epoch}',
                '--warm_start_modules=low_actor_flow', '--agent.freeze_low_actor=True']
    return cmd


def _drained(run_dir, step, online_steps):
    """Whether the checkpoint holds one update per env step after warmup: an arm stopped in its drain owes more."""
    with open(os.path.join(run_dir, f'progress_{step}.json')) as f:
        return json.load(f).get('updates', 0) >= online_steps - WARMUP_STEPS


def _last_line(log_path):
    """The last non-empty line of an arm's log (progress bars end in \\r), for why it exited."""
    with open(log_path, 'rb') as f:
        f.seek(max(0, os.path.getsize(log_path) - 4096))
        lines = [s.strip() for s in re.split(r'[\r\n]', f.read().decode(errors='replace')) if s.strip()]
    return lines[-1] if lines else '(empty log)'


def run_arms(root, popen=subprocess.Popen, print_fn=print, sleep_fn=time.sleep, link_fn=wait_for_link):
    """The detached runner: each unfinished arm in order, resuming from its last checkpoint.

    An arm that exits non-zero is resumed up to `RETRIES` times without progress, each once the link to
    Spot is steady again (10 s apart in sim), then the runner moves to the next arm. SIGINT to the process
    group (`kill -INT -- -PID`) reaches the arm too, which saves its buffer and weights; the runner waits for
    that, then stops without a retry.
    """
    path = os.path.join(root, 'session.json')
    session = load_session(path)
    why = missing_warm_start(session)
    if why is not None:
        print_fn(why, flush=True)
        return 1
    session['runner_pid'] = os.getpid()
    save_session(path, session)
    try:
        return _run_arms(root, path, session, popen, print_fn, sleep_fn, link_fn)
    finally:  # a stale pid could later match an unrelated process in a recreated container
        session['runner_pid'] = None
        save_session(path, session)


def _run_arms(root, path, session, popen, print_fn, sleep_fn, link_fn):
    online_steps = int(os.environ.get('SPOT_ONLINE_STEPS') or 18000)
    os.makedirs(os.path.join(root, 'logs'), exist_ok=True)
    failed = 0
    for arm in session['arms']:
        record = session['runs'][arm]
        if record['status'] == 'done':
            continue
        attempt = 0
        while attempt <= RETRIES:
            if attempt and session['hostname'] == 'sim':
                print_fn(f'=== {arm}: resuming in 10 s (retry {attempt}/{RETRIES})', flush=True)
                sleep_fn(10)
            elif attempt:  # the Ethernet may be out or being replugged: waiting for it is not a retry
                print_fn(f'=== {arm}: resuming once the link to Spot is steady (retry {attempt}/{RETRIES})', flush=True)
                link_fn(session['hostname'], sleep_fn=sleep_fn, print_fn=lambda m: print_fn(m, flush=True))
            clean_tmp(root, arm, print_fn)
            restore = latest_checkpoint(root, arm, print_fn)
            if restore is not None and restore[1] >= online_steps and _drained(*restore, online_steps):
                record['status'] = 'done'
                save_session(path, session)
                break
            cmd = arm_command(root, arm, session['hostname'], online_steps, restore, session.get('warm_start'))
            record['status'] = 'running'
            save_session(path, session)
            log_path = os.path.join(root, 'logs', f'{arm}.log')
            print_fn(f'=== {arm}: {" ".join(cmd)}\n    log: {log_path}', flush=True)
            stopped = False
            with open(log_path, 'a') as log:
                env = dict(os.environ, SPOT_ARM=arm, SPOT_ARM_INDEX=str(session['arms'].index(arm)),
                           SPOT_ARM_COUNT=str(len(session['arms'])))
                proc = popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
                while True:
                    try:
                        code = proc.wait()
                        break
                    except KeyboardInterrupt:  # the arm got the same SIGINT and is saving; never kill it
                        stopped = True
                        print_fn(f'{arm}: interrupted, waiting for it to save', flush=True)
            record['run_dirs'] = sorted({os.path.dirname(p) for p in glob.glob(
                os.path.join(root, 'runs', arm, '**', 'flags.json'), recursive=True)})
            record['exit_code'] = code
            record['status'] = 'stopped' if stopped else ('done' if code == 0 else 'failed')
            save_session(path, session)
            print_fn(f'=== {arm}: {record["status"]} (exit {code})', flush=True)
            if stopped:
                return code or 1
            if code == POSE_JUMP_EXIT:
                record['status'] = 'stopped'
                save_session(path, session)
                print_fn(f'=== {arm}: pose jump, stopping. Point Spot at the AprilTag, run `spot` and answer r.',
                         flush=True)
                return code
            if record['status'] == 'done':
                break
            print_fn(f'    why: {_last_line(log_path)}', flush=True)
            # A run that checkpointed further than it started (a link drop mid-run) restarts the count, so only
            # failures that make no progress use up the retries.
            after = latest_checkpoint(root, arm, print_fn)
            progressed = after is not None and (restore is None or after[1] > restore[1])
            attempt = 1 if progressed else attempt + 1
        if record['status'] != 'done':
            failed = code or 1
            print_fn(f'=== {arm}: failed {RETRIES + 1} times without progress, moving on to the next arm', flush=True)
    print_fn('=== all arms done' if not failed else '=== finished with failed arms', flush=True)
    return failed


def launch_runner(root):
    """Start `run_arms` detached from this terminal, in its own session. Returns its pid."""
    os.makedirs(os.path.join(root, 'logs'), exist_ok=True)
    log = open(os.path.join(root, 'logs', 'runner.log'), 'a')
    proc = subprocess.Popen(
        [sys.executable, '-m', 'deploy.spot_session', '--run', root],
        cwd=REPO, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
    )  # fmt: skip
    return proc.pid


def _ask_pose(prompt, client, input_fn, default, path=None, period=0.2):
    """Robot: the vision pose when the operator presses Enter. Sim: Enter, or 'x,y[,yaw]' in the grid.

    On the robot, `path` (a list) also gets the (x, y) poses sampled every `period` s while waiting.
    """
    if default is None:
        done = threading.Event()

        def sample():
            while not done.wait(period):
                s = client.get_state()
                path.append((s['x'], s['y']))

        sampler = threading.Thread(target=sample, daemon=True)
        if path is not None:
            sampler.start()
        input_fn(prompt)
        done.set()
        if path is not None:
            sampler.join()
        s = client.get_state()
        if path is not None:
            path.append((s['x'], s['y']))
        return s['x'], s['y'], s['yaw']
    text = input_fn(f'{prompt} [sim: Enter for {default[:2]}, or type x,y]').strip()
    if not text:
        return default
    v = [float(t) for t in text.split(',')]
    return v[0], v[1], v[2] if len(v) > 2 else 0.0


def run_session(root, hostname, make_client, input_fn=input, print_fn=print, launch_fn=launch_runner, sim=False,
                pretrain_fn=None):
    """The guided flow. Returns the session dict it launched, or None when it launched nothing."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, 'session.json')
    session = None
    if os.path.exists(path):
        old = load_session(path)
        pid = old.get('runner_pid')
        if pid and _pid_alive(pid):
            print_fn(f'A runner (pid {pid}) is still driving Spot. Stop it first: kill -INT -- -{pid}')
            return None
        answer = ''
        while answer not in ('r', 'n'):
            answer = input_fn(f'A previous session exists in {root}. [r]esume / [n]ew: ').strip().lower()[:1]
        if answer == 'r':
            session = old
            why = missing_warm_start(session)
            if why is not None:
                print_fn(why)
                return None
            for arm in ARMS:
                if arm not in session['arms']:
                    session['arms'].append(arm)
                session['runs'].setdefault(arm, dict(status='pending', run_dirs=[]))
        else:
            old_dir = os.path.join(root, 'old_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
            os.makedirs(old_dir)
            for name in os.listdir(root):
                if not name.startswith('old_') and name != WALK_DIR:  # the warm start knows nothing of the room
                    shutil.move(os.path.join(root, name), old_dir)
            print_fn(f'Previous session moved to {old_dir}')

    if session is None and pretrain_fn is not None:  # a resumed session keeps the warm start it was started with
        offer_walk_pretrain(root, input_fn, print_fn, pretrain_fn)

    client = make_client()
    tag_id = None if session is None else session['tag_id']
    input_fn('Point Spot at the AprilTag and press Enter.')
    found = client.detect_fiducial(tag_id)
    while found is None:
        input_fn(NOT_DETECTED)
        found = client.detect_fiducial(tag_id)
    tag_id, tag_pose = found
    frame = RunFrame(tag_pose)
    print_fn(f'Tag {tag_id} found.')

    if session is None:
        walked = []  # vision-frame xy along both legs: the runs are fenced to within --fence_radius of it
        end = frame.to_run(*_ask_pose('Walk Spot to the END point, then press Enter.', client, input_fn,
                                      SIM_END if sim else None, walked))
        start = frame.to_run(*_ask_pose('Walk Spot back to the START (near the tag), then press Enter.', client,
                                        input_fn, SIM_START if sim else None, walked))
        line = [frame.to_run(x, y, 0.0)[:2] for x, y in walked] or [end[:2], start[:2]]  # sim: the end-start line
        thinned = [list(map(float, line[0]))]
        for q in line[1:]:  # standing still adds nothing: keep points 0.1 m apart
            if math.hypot(q[0] - thinned[-1][0], q[1] - thinned[-1][1]) >= 0.1:
                thinned.append(list(map(float, q)))
        walk = walk_checkpoint(root)  # recorded once: every launch of this session uses the same warm start
        session = dict(
            tag_id=tag_id,
            end_tag=list(end),
            start_tag=list(start),
            path=thinned,
            created=datetime.datetime.now().isoformat(timespec='seconds'),
            hostname=hostname,
            arms=list(ARMS),
            runs={arm: dict(status='pending', run_dirs=[]) for arm in ARMS},
            warm_start=None if walk is None else os.path.join(walk[0], f'params_{walk[1]}.pkl'),
        )
        print_fn(f'Saved in the tag frame: end {end[:2]}, start {start[:2]}, walked path of {len(thinned)} points')
        if math.hypot(end[0] - start[0], end[1] - start[1]) < 1.0:  # twice the default goal_tol
            print_fn('WARNING: end and start are under 1 m apart, so one step can reach both goals.')
    else:
        print_fn(f'Resuming: end {session["end_tag"][:2]}, start {session["start_tag"][:2]} (tag frame)')
    session['tag_id'] = tag_id  # a resume with tag_id cleared to null switches to the tag found now
    session['tag_pose'] = list(tag_pose)  # vision frame on the robot, grid frame in the sim
    session['hostname'] = hostname
    save_session(path, session)

    input_fn('Release control on the tablet now; Spot will stand and start moving. Press Enter to start.')
    pid = launch_fn(root)
    print_fn(
        f'Running the arms in the background (runner pid {pid}).\n'
        f'  Logs:    {os.path.join(root, "logs")}/{{runner,phys,sharsa,dual,geo,ntfields,ipp}}.log\n'
        f'  Status:  {path}\n'
        f'  Stop:    Ctrl+C here, or spot stop   (the running arm saves its buffer and weights first)\n'
        f'  Resume:  spot, then answer r'
    )
    return session


def main(sim=False):
    if sim:
        root = os.environ.get('SPOT_SESSION_ROOT', os.path.join(REPO, 'exp', 'spot_session_sim'))
        hostname, make_client = 'sim', SimSessionClient
    else:
        missing = [k for k in ('SPOT_IP', 'SPOT_USERNAME', 'SPOT_PASSWORD') if not os.environ.get(k)]
        if missing:
            sys.exit(f'Set {", ".join(missing)} in the environment before running the Spot session.')
        root = os.environ.get('SPOT_SESSION_ROOT', '/mnt/data/spot_session')
        hostname = os.environ['SPOT_IP']

        def make_client():
            from deploy.spot_client import SpotClient

            while True:
                client = SpotClient(hostname, pose_source='vision')
                try:
                    client.connect()  # no lease: the operator drives with the tablet during setup
                    return client
                except Exception as exc:  # noqa: BLE001 - only a dropped link is retried
                    if type(exc).__name__ == 'UnimplementedError':  # Spot still booting: auth is not up yet
                        print('Spot is still booting: connecting again in 2 s', flush=True)
                        time.sleep(2.0)
                        continue
                    if not _is_link_loss(exc):
                        raise
                    print(f'Spot unreachable ({type(exc).__name__}): waiting for the link, then connecting again')
                    wait_for_link(hostname)

    print('Spot session: face the AprilTag, mark the END, mark the START, then the eight arms run on their own.')
    run_session(os.path.abspath(root), hostname, make_client, sim=sim, pretrain_fn=pretrain_walk)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--run']:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # survive the SSH session going away
        signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))  # unwinds through run_arms, which clears runner_pid
        sys.exit(run_arms(sys.argv[2]))
