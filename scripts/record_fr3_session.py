#!/usr/bin/env python3
"""Record the desktop, camera streams and ROS control path in one session."""
import json
import math
import os
from pathlib import Path
import signal
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STOP_FREE_BYTES = 302 * 1024**3


def recording_budget(parent, mode, env):
    """Budget peak disk usage before opening the desktop recorder or starting ROS."""
    minutes = float(env.get('FR3_RECORD_BUDGET_MINUTES', '2'))
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError('FR3_RECORD_BUDGET_MINUTES 需要是大于零的有限分钟数。')
    rgbd = mode == 'live' and env.get('FR3_RECORD_RGBD') == 'true'
    snapshots = mode == 'live' and env.get('FR3_RECORD_OBSERVATIONS') == 'true'
    resolution = env.get('TELEOP_CAMERA_RESOLUTION', '640x480')
    rates = []
    for path in sorted(parent.glob('*/session.json'), reverse=True):
        try:
            previous = read_summary(path)
            if (previous.get('mode') != mode or not previous.get('recording_complete') or
                    previous.get('record_rgbd') != rgbd or previous.get('record_observations', False) != snapshots or
                    previous.get('camera_resolution') != resolution):
                continue
            duration = previous['ended_unix_s']-previous['started_unix_s']
            if duration >= 30:
                size = sum(p.stat().st_size for p in path.parent.rglob('*') if p.is_file())
                rates.append(size/duration)
            if len(rates) == 3:
                break
        except (OSError, KeyError, TypeError, ValueError):
            continue
    fallback = 3*1024**2
    if rgbd:
        width, height = map(int, resolution.split('x'))
        fallback += width*height*5*30
    rate = 1.25*max(rates) if rates else fallback
    return minutes, math.ceil(rate*60*minutes)


def stop(process):
    if process is None or process.poll() is not None:
        return
    for sig, timeout in ((signal.SIGINT, 35), (signal.SIGTERM, 10), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=timeout)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def read_summary(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def inspect_recording(directory, result):
    import rosbag

    messages = {}
    try:
        with rosbag.Bag(str(directory / 'robot.bag')) as bag:
            for topic, info in bag.get_type_and_topic_info().topics.items():
                messages[topic] = info.message_count
            if result.get('hand_mapping') == 'continuous':
                result['hand_observation_modes'] = sorted({
                    msg.data for _, msg, _ in bag.read_messages(topics=['/fr3_allegro/hand_gesture'])
                    if msg.data.startswith('continuous_')
                })
    except (OSError, rosbag.ROSBagException) as exc:
        result['bag_error'] = str(exc)
    result['messages'] = messages
    video = read_summary(directory / 'screen_summary.json')
    clock = read_summary(directory / 'clock_and_hand_summary.json')
    result['video'] = video
    result['time_alignment'] = clock
    rgbd = directory / 'rgbd.db3'
    result['rgbd_bytes'] = rgbd.stat().st_size if rgbd.is_file() else 0
    result['perception_files'] = sorted(str(p.relative_to(directory)) for p in
                                        (directory / 'perception').rglob('frames.jsonl') if p.stat().st_size)
    checks = {
        'joint_states': messages.get('/fr3_allegro/joint_states', 0),
        'camera_packets': messages.get('/fr3_allegro/camera_packet', 0),
        'screen': video.get('eos') and not video.get('error') and
                  video.get('container_timeline', {}).get('usable_frame_mapping'),
        'simulation_clock': clock.get('sim_clock_messages', 0),
        'camera_timeline': clock.get('camera_rows', 0),
    }
    if result['mode'] == 'live' and result.get('record_rgbd', True):
        streams = set()
        if rgbd.is_file():
            try:
                with sqlite3.connect(rgbd.as_uri() + '?mode=ro', uri=True) as db:
                    streams = {row[0] for row in db.execute(
                        'SELECT t.name FROM topics t WHERE t.name LIKE ? '
                        'AND EXISTS (SELECT 1 FROM messages m WHERE m.topic_id=t.id)', ('%/image/data',))}
            except sqlite3.Error as exc:
                result['rgbd_error'] = str(exc)
        result['rgbd_image_topics'] = sorted(streams)
        checks.update(rgb=any('/Color_' in s for s in streams), depth=any('/Depth_' in s for s in streams),
                      perception=result['perception_files'])
    result['missing'] = [name for name, ok in checks.items() if not ok]
    if result.get('record_observations'):
        result['observation_frames'] = len(list((directory / 'observation_frames').glob('*/frame.json')))
        if not result['observation_frames']:
            result['missing'].append('observation_frames_after_C')
    result['recording_complete'] = not result['missing']


def revision():
    if shutil.which('git'):
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', 'run.sh'],
                                 cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if tracked.returncode == 0:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
            changed = bool(subprocess.check_output(['git', 'status', '--porcelain', '--', '.'], cwd=ROOT))
            return commit, changed
    archived = (ROOT / 'reproduction/fr3/source-revision.txt').read_text().strip()
    return (archived if len(archived) == 40 else 'continuous-hand-20261211-unversioned'), None


def main():
    mode, *launch = sys.argv[1:]
    parent = Path(os.environ.get('FR3_RECORDING_ROOT', Path.home() / 'handarm/results/fr3-teleop-recordings')).expanduser().resolve()
    parent.mkdir(exist_ok=True, parents=True)
    try:
        minutes, budget = recording_budget(parent, mode, os.environ)
    except ValueError as exc:
        print('录制未启动。' + str(exc), file=sys.stderr)
        return 2
    free_start = shutil.disk_usage(parent).free
    available = max(0, free_start-STOP_FREE_BYTES)/1024**3
    if free_start < STOP_FREE_BYTES+budget:
        print('录制未启动。302 GiB 停录线以上可用 %.2f GiB，本次计划 %.1f 分钟预计需要 %.2f GiB。'
              % (available, minutes, budget/1024**3), file=sys.stderr)
        return 2
    print('302 GiB 停录线以上可用 %.2f GiB，本次按 %.1f 分钟预估 %.2f GiB，可手动结束或继续录制。'
          % (available, minutes, budget/1024**3), flush=True)
    profile_path = os.environ.get('FR3_PINCH_PROFILE')
    profile = Path(profile_path).expanduser().read_bytes() if profile_path else None
    directory = Path(tempfile.mkdtemp(prefix=time.strftime('%Y%m%d-%H%M%S-'), dir=parent))
    print('本次录制目录', directory, flush=True)
    env = os.environ.copy()
    if profile is not None:
        # Preserve the numeric reference actually used, even if the operator
        # later selects a different one for another session.
        saved_profile = directory / 'left-pinch.json'
        saved_profile.write_bytes(profile)
        env['FR3_PINCH_PROFILE'] = str(saved_profile)
    env['FR3_RECORDING_DIRECTORY'] = str(directory)
    env['TELEOP_ROBOT_FEEDBACK_FILE'] = str(directory / 'robot_feedback.json')
    record_rgbd = mode == 'live' and env.get('FR3_RECORD_RGBD') == 'true'
    record_observations = mode == 'live' and env.get('FR3_RECORD_OBSERVATIONS') == 'true'
    env.pop('TELEOP_RGBD_RECORDING_FILE', None)
    env.pop('TELEOP_WRIST_DIAGNOSTICS_DIRECTORY', None)
    env.pop('TELEOP_OBSERVATION_DIRECTORY', None)
    if record_observations:
        env['TELEOP_OBSERVATION_DIRECTORY'] = str(directory / 'observation_frames')
    if record_rgbd:
        env['TELEOP_RGBD_RECORDING_FILE'] = str(directory / 'rgbd.db3')
        env['TELEOP_WRIST_DIAGNOSTICS_DIRECTORY'] = str(directory / 'perception')
    affinity = ['taskset', '-c', env['FR3_VISION_CPUS']] if env.get('FR3_VISION_CPUS') else []
    helpers = ROOT / 'scripts/feedback_capture'
    screen = robot = clock = None
    code, changed = revision()
    result = {
        'hand_mapping': env.get('FR3_HAND_MAPPING', 'continuous'),
        'mode': mode, 'wrist': env.get('FR3_WRIST_OBSERVATION', 'baseline'),
        'control_point': env.get('FR3_CONTROL_POINT', 'wrist'), 'scene': Path(env['FR3_WORLD']).name,
        'code': code, 'code_had_uncommitted_changes': changed,
        'record_rgbd': record_rgbd,
        'record_observations': record_observations,
        'pinch_profile': 'left-pinch.json' if profile is not None else None,
        'camera_resolution': env.get('TELEOP_CAMERA_RESOLUTION', '640x480'),
        'free_start_bytes': free_start, 'stop_reserve_bytes': STOP_FREE_BYTES,
        'budget_minutes': minutes, 'budget_bytes': budget,
        'started_unix_s': time.time(),
    }

    def interrupted(sig, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (directory / 'screen.log').open('w') as log:
            screen = subprocess.Popen(affinity + [sys.executable, str(helpers / 'record_screen_clock.py'), str(directory)],
                                      env=env, start_new_session=True, stdout=log, stderr=log)
        deadline = time.monotonic() + 12
        while not (directory / 'screen_ready.json').exists():
            if screen.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('录屏启动失败，详见 ' + str(directory / 'screen.log'))
            time.sleep(.1)
        robot = subprocess.Popen(launch, env=env, start_new_session=True)
        with (directory / 'clock.log').open('w') as log:
            clock = subprocess.Popen(affinity + [sys.executable, str(helpers / 'record_ros_clock_and_hand.py'), str(directory)],
                                     env=env, start_new_session=True, stdout=log, stderr=log)
        while robot.poll() is None:
            if shutil.disk_usage(parent).free < STOP_FREE_BYTES:
                result['stopped_for_disk_reserve'] = True
                result['stop_reason'] = 'disk_reserve'
                print('已达到磁盘预留线，正在结束运行并保存视频。', flush=True)
                break
            if clock.poll() is not None:
                raise RuntimeError('时钟记录提前结束，详见 ' + str(directory / 'clock.log'))
            if screen.poll() is not None:
                raise RuntimeError('录屏提前结束，详见 ' + str(directory / 'screen.log'))
            time.sleep(.15)
        if robot.returncode:
            raise RuntimeError('ROS 启动程序退出，状态码 ' + str(robot.returncode))
    except KeyboardInterrupt:
        result['stop_reason'] = 'interrupt'
    except (OSError, RuntimeError) as exc:
        result['stop_reason'] = 'recording_error'
        result['error'] = str(exc)
        raise
    else:
        result.setdefault('stop_reason', 'launch_finished')
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop(robot)
        stop(clock)
        stop(screen)
        result['ended_unix_s'] = time.time()
        result['free_end_bytes'] = shutil.disk_usage(parent).free
        inspect_recording(directory, result)
        (directory / 'session.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        if result.get('stopped_for_disk_reserve'):
            print('录制因磁盘达到 302 GiB 停录线而提前结束。', flush=True)
        print('录制已保存。' if result['recording_complete'] else '本次录制有缺项，详见 session.json。', directory, flush=True)
    if result.get('stopped_for_disk_reserve'):
        return 2
    return 0 if result['recording_complete'] else 1


if __name__ == '__main__':
    sys.exit(main())
