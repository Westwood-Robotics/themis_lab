"""Draft only: fail-closed ownership of one RL launcher and its direct child roles."""
import fcntl, json, os, signal, subprocess, sys, time, uuid
from pathlib import Path

RUN = Path(__file__).resolve().parent / 'logs' / 'session'
LAUNCHERS = {'bootup_rl_ground.sh'}
MODULES = {
 'bear_right_leg':'Startup.run_bear', 'bear_left_leg':'Startup.run_bear',
 'bear_right_arm':'Startup.run_bear', 'bear_left_arm':'Startup.run_bear', 'bear_head':'Startup.run_bear',
 'dxl_right_hand':'Startup.run_dxl', 'dxl_left_hand':'Startup.run_dxl',
 'fts_right_hand':'Startup.run_fts', 'fts_left_hand':'Startup.run_fts',
 'sense':'Startup.run_sense', 'controller':'RL.entry', 'scope':'RL.scope',
 'initialize':'Play.Others.initialize', 'initialize_from_chair':'Play.Others.initialize_from_chair',
 'initialize_no_fingers':'RL.initialize',
 'shadow_air':'RL.entry', 'shadow_ground':'RL.entry',
}
CONFLICT_MODULES = frozenset(MODULES.values()) | {'Startup.reset_memory','Play.Control.control_manager','Play.Locomotion.locomotion_manager','Play.Locomotion.locomotion_planner','Play.Command.command_manager','Startup.run_estimation'}
CONFLICT_STATES = ('simulation','bear_right_leg','bear_left_leg','bear_right_arm','bear_left_arm','bear_head','dxl_right_hand','dxl_left_hand','fts_right_hand','fts_left_hand','sense','estimation','control','locomotion_manager','locomotion_planner','manipulation','command','posture','auxiliary')
STOP_ORDER = ('shadow_air','shadow_ground','controller','scope','initialize','initialize_from_chair','initialize_no_fingers','sense','fts_right_hand','fts_left_hand','dxl_right_hand','dxl_left_hand','bear_right_leg','bear_left_leg','bear_right_arm','bear_left_arm','bear_head','screen','launcher')

def stat(pid):
    s = Path(f'/proc/{pid}/stat').read_text(); v=s[s.rfind(')')+2:].split()
    return v[19],v[0]
def argv(pid): return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
def live(record):
    try:
        start,state=stat(record['pid']); return start==record['starttime'] and state!='Z'
    except (OSError,ValueError,IndexError): return False
def ancestor(pid):
    current=os.getppid()
    for _ in range(64):
        if current==pid: return True
        try:
            info=Path(f'/proc/{current}/stat').read_text().split(') ',1)[1].split()
            parent=int(info[1])
        except (OSError,ValueError,IndexError): return False
        if parent<=1 or parent==current: return False
        current=parent
    return False

def read(role): return json.loads((RUN/(role+'.json')).read_text())
def save(role,pid,script=''):
    obj={'pid':int(pid),'starttime':stat(pid)[0],'script':script}
    with (RUN/(role+'.json')).open('x') as f: json.dump(obj,f)
def claim(pid,script):
    if script not in LAUNCHERS or int(pid)!=os.getppid(): raise RuntimeError('invalid launcher identity')
    RUN.parent.mkdir(parents=True, exist_ok=True)
    lock_path=RUN.parent / 'session.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if RUN.exists():
            if RUN.is_symlink() or not (RUN/'complete.json').is_file():
                raise RuntimeError('previous session is incomplete; review it before restarting')
            expected=set(STOP_ORDER)|{'initialize','initialize_from_chair'}
            for item in RUN.glob('*.json'):
                if item.stem=='complete' or item.name in ('initialize.result.json','initialize_from_chair.result.json','initialize_no_fingers.result.json','shadow_air.result.json','shadow_ground.result.json'): continue
                if item.stem not in expected: raise RuntimeError('unknown session record')
                if live(read(item.stem)): raise RuntimeError('previous owned process still running: '+item.stem)
            archive=RUN.parent / (RUN.name+'_completed_'+uuid.uuid4().hex)
            RUN.rename(archive)
        RUN.mkdir(mode=0o700); save('launcher',pid,script)
    print('RL session claimed',flush=True)
def register_screen(name):
    owner=read('launcher')
    if os.getppid()!=owner['pid'] or not live(owner) or name!='themis_rl_'+str(owner['pid']):
        raise RuntimeError('screen registration is not from current launcher')
    matches=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal(): continue
        try:
            args=argv(proc.name)
            if b'-dmS' in args and name.encode() in args and any(Path(os.fsdecode(a)).name.upper()=='SCREEN' for a in args if a): matches.append(int(proc.name))
        except (OSError,ValueError): continue
    if len(matches)!=1: raise RuntimeError('cannot uniquely identify screen server')
    save('screen',matches[0],name)

def idle_screen(pid):
    children={}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal(): continue
        try:
            x=(proc/'stat').read_text().split(') ',1)[1].split()
            if x[0]!='Z': children.setdefault(int(x[1]),[]).append(int(proc.name))
        except (OSError,ValueError,IndexError): continue
    for child in children.get(pid,[]):
        args=argv(child)
        if not args or Path(os.fsdecode(args[0])).name not in ('bash','sh','dash') or children.get(child):
            raise RuntimeError('screen has unregistered or active descendants')

def active_thread_states(values,no_fingers=False):
    return {k:float(values[k][0]) for k in CONFLICT_STATES if k in values and float(values[k][0])!=0
            and not (no_fingers and k in ('dxl_right_hand','dxl_left_hand','fts_right_hand','fts_left_hand') and float(values[k][0])==3.)}

def require_idle():
    from .process_conflicts import require_no_conflicts, is_rl_writer_module
    require_no_conflicts()
    blocked=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal(): continue
        try:
            args=argv(proc.name)
            if any(is_rl_writer_module(os.fsdecode(a)) for a in args if a):
                blocked.append((proc.name, 'RL writer'))
            for module in CONFLICT_MODULES:
                if module.encode() in args: blocked.append((proc.name,module))
        except (FileNotFoundError,ProcessLookupError): continue
        except PermissionError as exc: raise RuntimeError('cannot audit all process identities') from exc
    if blocked: raise RuntimeError('existing command processes: '+repr(blocked))

def clear_estop():
    # Exited drivers leave 4 or, in practice after an E-stop, 3. State 3 needs operator confirmation;
    # a real motor fault is reported again by run_bear when the driver restarts.
    require_idle()
    from .shared_adapter import segment
    state_segment=segment('THREAD_STATE',writable=True)
    try:
        values=state_segment.get()
        chains=('bear_right_leg','bear_left_leg','bear_right_arm','bear_left_arm','bear_head')
        stale=[k for k in chains if float(values[k][0])==4.]
        error=[k for k in chains if float(values[k][0])==3.]
        if error:
            print('BEAR error state left by last run:',error,flush=True)
            with open('/dev/tty') as tty:
                print('Type ESTOP and ENTER only if the last run ended with the physical E-stop and it is now released: ',end='',flush=True)
                if tty.readline().strip()!='ESTOP': raise RuntimeError('BEAR error state kept; diagnose before restarting')
            stale+=error
        if stale:
            state_segment.set({k:[0.] for k in stale})
            print('Cleared stale E-stop state:',stale,flush=True)
    finally:
        state_segment.close()

def preflight(no_fingers=False):
    # Read-only: never reset shared memory or stop another process.
    require_idle()
    from .shared_adapter import segment
    state_segment=segment('THREAD_STATE')
    try:
        values=state_segment.get()
    finally:
        state_segment.close()
    active=active_thread_states(values,no_fingers)
    if active: raise RuntimeError('nonzero thread states: '+repr(active))
    print('read-only process and thread-state preflight passed',flush=True)

def check_gamepad():
    matches=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal(): continue
        try:
            args=argv(proc.name)
            if b'Startup.run_gamepad' in args and b'-m' in args and stat(proc.name)[1]!='Z': matches.append(int(proc.name))
        except (FileNotFoundError,ProcessLookupError): continue
        except PermissionError as exc: raise RuntimeError('cannot inspect gamepad processes') from exc
    if len(matches)!=1: raise RuntimeError('expected exactly one Startup.run_gamepad instance; found '+repr(matches))
    print('One existing gamepad producer:',matches[0],flush=True)

def preflight_existing():
    """Do not start, stop, or take ownership of existing motor and sensor drivers."""
    from .driver_handoff import snapshot
    from .shared_adapter import segment
    state_segment=segment('THREAD_STATE')
    try:
        identities = snapshot(state_segment.get())
    finally:
        state_segment.close()
    print('Existing IO verified at this instant:', identities, flush=True)
def run(role,args):
    if role not in MODULES: raise RuntimeError('unknown role')
    owner=read('launcher')
    if not live(owner): raise RuntimeError('launcher is not alive')
    if role in ('shadow_air','shadow_ground'):
        if args: raise RuntimeError('shadow role takes no arguments')
        log_path=RUN/(role+'.jsonl')
        args=['--observe','--seconds','30','--shadow-log',str(log_path)]
    elif role=='controller':
        if len(args)!=4 or args != ['--profile','test','--control','gamepad']: raise RuntimeError('C0 controller accepts only test/gamepad')
        if owner.get('script') != 'bootup_rl_ground.sh': raise RuntimeError('ground launcher required')
        args=['--run','--c0']+args
    elif role=='scope':
        if args: raise RuntimeError('bad scope args')
        args=['--console']
    elif args: raise RuntimeError('bad vendor args')
    if role in ('initialize','initialize_from_chair','initialize_no_fingers','shadow_air','shadow_ground'):
        save(role,os.getpid())
        child=subprocess.Popen([sys.executable,'-m',MODULES[role]]+args)
        def interrupt(_signum,_frame):
            try: child.send_signal(signal.SIGINT)
            except ProcessLookupError: pass
        signal.signal(signal.SIGINT,interrupt)
        result=child.wait()
        with (RUN/(role+'.result.json')).open('x') as f: json.dump({'returncode':result},f)
        sys.exit(result)
    save(role,os.getpid()); os.execv(sys.executable,[sys.executable,'-m',MODULES[role]]+args)
def wait_init(role):
    if role not in ('initialize','initialize_from_chair','initialize_no_fingers','shadow_air','shadow_ground'): raise RuntimeError('invalid role')
    until=time.monotonic()+60
    path=RUN/(role+'.result.json')
    while not path.exists() and time.monotonic()<until: time.sleep(.1)
    if not path.exists(): raise RuntimeError('initialization did not complete within 60s')
    if json.loads(path.read_text()).get('returncode')!=0: raise RuntimeError('initialization failed')
    print('owned initialization completed successfully',flush=True)
def finish_owned_interrupt(role, record, state_before):
    """Clear only an owned SIGINT exit confirmed by that session's traceback."""
    if state_before != 1. or live(record):
        return
    log_record = RUN / 'driver_log_dir.txt'
    if not log_record.is_file():
        return
    log_dir = Path(log_record.read_text().strip()).resolve()
    if log_dir.parent != RUN.parent.resolve() or not log_dir.name.startswith('driver_startup_'):
        raise RuntimeError('invalid owned driver log directory')
    window = ('bear_right_leg','bear_left_leg','bear_right_arm','bear_left_arm','bear_head').index(role)
    log = log_dir / ('screen_' + str(window) + '.log')
    for _ in range(12):
        text = log.read_text(errors='replace') if log.exists() else ''
        traceback_tail = text.rsplit('Traceback (most recent call last):', 1)
        if len(traceback_tail) == 2 and 'KeyboardInterrupt' in traceback_tail[1].splitlines():
            break
        time.sleep(.1)
    else:
        print('Preserved driver state; no owned KeyboardInterrupt evidence:', role, flush=True)
        return
    from .shared_adapter import segment
    states = segment('THREAD_STATE', writable=True)
    try:
        value = float(states.get()[role][0])
        if value != 2. or live(record):
            return
        receipt = dict(role=role,pid=record['pid'],starttime=record['starttime'],
                       reason='owned SIGINT followed by KeyboardInterrupt',
                       state_before=state_before,state_after=value,log=str(log),time=time.time())
        history = RUN / 'stop_interrupts'
        history.mkdir(exist_ok=True)
        (history/(role+'.json')).write_text(json.dumps(receipt,indent=2))
        states.set({role:[0.]})
        print('Cleared completed owned KeyboardInterrupt state:', role, flush=True)
    finally:
        states.close()

def stop_one(role):
    path=RUN/(role+'.json')
    if not path.exists(): return
    record=read(role); pid=record['pid']
    if not live(record): print(role,'already exited'); return
    if role=='launcher' and ancestor(pid): print('launcher ancestor will exit naturally'); return
    if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'): raise RuntimeError('pidfd unavailable')
    state_before = None
    if role.startswith('bear_'):
        from .shared_adapter import segment
        states = segment('THREAD_STATE')
        try: state_before = float(states.get()[role][0])
        finally: states.close()
    fd=os.pidfd_open(pid,0)
    try:
        if not live(record): raise RuntimeError('process identity changed')
        args=argv(pid)
        valid=(any(Path(os.fsdecode(a)).name==record['script'] for a in args if a) if role=='launcher' else (b'-dmS' in args and record['script'].encode() in args) if role=='screen' else (b'RL.owned_process' in args and role.encode() in args) if role in ('initialize','initialize_from_chair','initialize_no_fingers','shadow_air','shadow_ground') else MODULES[role].encode() in args)
        if role=='screen': idle_screen(pid)
        if not valid: raise RuntimeError('command mismatch for '+role)
        signal.pidfd_send_signal(fd,signal.SIGTERM if role in ('launcher','screen') else signal.SIGINT)
        print('signalled owned',role,pid,flush=True)
    finally: os.close(fd)
    until=time.monotonic()+20
    while live(record) and time.monotonic()<until: time.sleep(.1)
    if live(record): raise RuntimeError(role+' did not exit; inspect before continuing')
    if role.startswith('bear_'):
        finish_owned_interrupt(role, record, state_before)
def stop():
    read('launcher')
    with (RUN/'stop.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('owned shutdown already in progress')
        if (RUN/'complete.json').exists():
            print('Owned session already stopped',flush=True); return
        for role in STOP_ORDER: stop_one(role)
        with (RUN/'complete.json').open('x') as f: json.dump({'completed_at':time.time()},f)
        print('Owned process stop completed; session record retained.',flush=True)
if __name__=='__main__':
    try:
        if sys.argv[1]=='claim' and len(sys.argv)==4: claim(sys.argv[2],sys.argv[3])
        elif sys.argv[1]=='preflight' and len(sys.argv)==2: preflight()
        elif sys.argv[1]=='preflight-no-fingers' and len(sys.argv)==2: preflight(no_fingers=True)
        elif sys.argv[1]=='clear-estop' and len(sys.argv)==2: clear_estop()
        elif sys.argv[1]=='check-gamepad' and len(sys.argv)==2: check_gamepad()
        elif sys.argv[1]=='stop-shadow' and len(sys.argv)==2:
            stop_one('shadow_air'); stop_one('shadow_ground')
        elif sys.argv[1]=='stop-initialization' and len(sys.argv)==2:
            stop_one('initialize_from_chair'); stop_one('initialize_no_fingers')
        elif sys.argv[1]=='preflight-existing' and len(sys.argv)==2: preflight_existing()
        elif sys.argv[1]=='register-screen' and len(sys.argv)==3: register_screen(sys.argv[2])
        elif sys.argv[1]=='wait-init' and len(sys.argv)==3: wait_init(sys.argv[2])
        elif sys.argv[1]=='run' and len(sys.argv)>=3: run(sys.argv[2],sys.argv[3:])
        elif sys.argv[1]=='stop' and len(sys.argv)==2: stop()
        else: raise ValueError('invalid arguments')
    except (OSError,ValueError,RuntimeError,KeyError,IndexError) as exc:
        print('Owned RL session error:',exc,file=sys.stderr,flush=True);sys.exit(1)
