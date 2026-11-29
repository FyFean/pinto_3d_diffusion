"""GPU availability guards shared by standalone evaluation scripts."""
import csv
import ntpath
import os
import subprocess


def inspect_gpus():
    """Read status only, with ordinary permissions; failure disables GPU use."""
    commands = {
        'devices': ['nvidia-smi', '--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
        'processes': ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'],
    }
    result = {}
    try:
        for name, command in commands.items():
            process = subprocess.run(command, capture_output=True, text=True, timeout=20)
            if process.returncode:
                raise RuntimeError(f'{name}: nvidia-smi exit {process.returncode}')
            result[name] = process.stdout
        result['verified'] = True
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        result.update(verified=False, error=str(error))
    return result


DESKTOP_GPU_PROCESSES = {
    'dwm.exe', 'logonui.exe', 'explorer.exe', 'shellexperiencehost.exe',
    'searchapp.exe', 'searchhost.exe', 'textinputhost.exe',
    'startmenuexperiencehost.exe', 'applicationframehost.exe', 'lockapp.exe',
    'adobenotificationclient.exe', 'powertoys.fancyzones.exe',
}


def blocking_gpu_processes(snapshot, uuid, own_pid=None):
    """Ignore only known UI executables; unknown processes remain blockers."""
    blockers = []
    for row in csv.reader(snapshot.get('processes', '').splitlines()):
        if not row or row[0].strip() != uuid:
            continue
        if len(row) < 3:
            raise ValueError('Cannot classify NVIDIA process row')
        pid, executable = row[1].strip(), ','.join(row[2:]).strip()
        if own_pid is not None and pid == str(own_pid):
            continue
        if ntpath.basename(executable.replace('/', '\\')).lower() in DESKTOP_GPU_PROCESSES:
            continue
        blockers.append(dict(pid=pid, executable=executable))
    return blockers


def select_gpu(snapshot, requested, cap_mb):
    """Require no non-UI compute processes, <=5% use, and >=75% memory free."""
    if requested == 'cpu':
        return None
    choices = []
    if snapshot['verified']:
        for row in csv.reader(snapshot['devices'].splitlines()):
            index, uuid, free, total, utilization = [value.strip() for value in row]
            blockers = blocking_gpu_processes(snapshot, uuid)
            idle = not blockers and int(utilization) <= 5
            enough_memory = int(free) >= max(4096, cap_mb + 2048, .75 * int(total))
            reasons = []
            if blockers:
                reasons.append('other application(s): '+', '.join(f"PID {p['pid']} {ntpath.basename(p['executable'])}" for p in blockers))
            if int(utilization) > 5:
                reasons.append(f'utilization {utilization}% exceeds 5%')
            if not enough_memory:
                reasons.append(f'only {free}/{total} MiB free')
            print(f"GPU {index}: {free}/{total} MiB free, utilization {utilization}%: "
                  + ('; '.join(reasons) if reasons else 'eligible (known desktop UI processes permitted)'), flush=True)
            if idle and enough_memory and requested in ('auto', index):
                choices.append((int(free), index))
    else:
        print('GPU availability could not be verified: '+snapshot.get('error','unknown inspection error'),flush=True)
    if requested not in ('auto', 'cpu') and not choices:
        raise RuntimeError('Requested GPU is busy or could not be verified. Use --device cpu.')
    return max(choices)[1] if choices else None


def ensure_gpu_still_idle(chosen):
    if chosen is None:
        return
    snapshot = inspect_gpus()
    if not snapshot['verified']:
        raise RuntimeError('Cannot verify GPU status; stopping GPU execution.')
    row = next(row for row in csv.reader(snapshot['devices'].splitlines()) if row[0].strip() == chosen)
    uuid = row[1].strip()
    others = blocking_gpu_processes(snapshot,uuid,own_pid=os.getpid())
    if others or int(row[2]) < 2048:
        raise RuntimeError('Another GPU process appeared or memory is low. Stop; rerun on CPU.')
