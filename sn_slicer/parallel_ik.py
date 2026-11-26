"""Independent numerical IK seeds. The owner keeps all physical planning."""

from .performance import timed, numeric_worker_call, merge_numeric_worker

from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
import multiprocessing

from .audit import PlanningError, SOLVER_HISTORY_SIZE


_kinematics = _generation = _running = None


class _StoppedSeed(Exception):
    pass


@dataclass(frozen=True)
class _SeedSettings:
    ik_evaluations: int
    position_tolerance: float
    orientation_tolerance: float
    log_solver_iterations: bool
    record_state: bool
    state_solver_iterations: bool
    performance_profiling: bool = False


class _SeedAudit:
    def __init__(self, generation):
        self.generation = generation
        self.events = []
        self.evaluations = deque(maxlen=SOLVER_HISTORY_SIZE)
        self.sequence = 0

    def checkpoint(self):
        while _generation.value == self.generation:
            if _running.wait(.05):
                return
        raise _StoppedSeed

    def record_solver_evaluation(self, value):
        self.evaluations.append((self.sequence, "record_solver_evaluation", (value,), {}))
        self.sequence += 1

    def record_solver_result(self, value):
        self.events.append((self.sequence, "record_solver_result", (value,), {}))
        self.sequence += 1

    def emit(self, stage, message, **kwargs):
        self.events.append((self.sequence, "emit", (stage, message), kwargs))
        self.sequence += 1

    def ordered_events(self):
        return [(name, args, kwargs) for _, name, args, kwargs in sorted(
            (*self.evaluations, *self.events), key=lambda record: record[0])]


def _initialize(machine, generation, running):
    from .kinematics import Kinematics

    global _kinematics, _generation, _running
    _kinematics = Kinematics(machine)
    _generation, _running = generation, running


def _ready():
    return _kinematics is not None


def _solve(generation, seed_index, seed, influencing, target, settings):
    audit = _SeedAudit(generation)
    try:
        candidate, profile = numeric_worker_call(lambda: _kinematics._solve_seed(seed_index, seed, influencing, target, settings, audit), settings.performance_profiling)
    except _StoppedSeed:
        return None
    except Exception as exc:
        # Repeat on the owner if a worker cannot solve a seed. The original
        # machine/geometry exception and traceback then reach the full audit.
        return type(exc).__name__
    return candidate, audit.ordered_events(), profile


def _solve_batch(generation, seeds, influencing, target, settings):
    # One IPC envelope per small batch. Each original seed retains its own
    # audit and profiling context; cancellation is checked by _solve.
    return [_solve(generation,index,seed,influencing,target,settings) for index,seed in seeds]


class _OwnerSeedAudit(_SeedAudit):
    """Capture the owner's seed in the same order/format as worker seeds."""
    def __init__(self, audit, running):
        super().__init__(None)
        self.owner=audit;self.running=running

    def checkpoint(self):
        if not self.owner.pause.is_set():self.running.clear()
        self.owner.checkpoint();self.running.set()


@timed('parallel.ik_worker_wait')
def _wait_for_seeds(pending):
    return wait(tuple(pending),timeout=.025,return_when=FIRST_COMPLETED)


@timed('parallel.ik_result_replay')
def _replay_seed_records(solved, audit):
    candidates=[]
    for candidate,events,profile in solved:
        merge_numeric_worker(profile)
        candidates.append(candidate)
        audit.checkpoint()
        replay=getattr(audit,'replay_seed_events',None)
        if replay is not None and getattr(audit,'_background',None) is not None:
            replay(events)
            continue
        for i,(name,args,kwargs) in enumerate(events):
            if i and i%64==0:audit.checkpoint()
            callback=getattr(audit,name,None)
            if callback is not None:callback(*args,**kwargs)
    return candidates


class SeedPool:
    def __init__(self, machine, workers):
        ctx = multiprocessing.get_context("spawn")
        self._generation = ctx.Value("Q", 0)
        self._running = ctx.Event()
        self._running.set()
        self._executor = ProcessPoolExecutor(workers, mp_context=ctx,
                initializer=_initialize, initargs=(machine, self._generation, self._running))
        try:
            self._warmup = [self._executor.submit(_ready) for _ in range(workers)]
        except (OSError, RuntimeError):
            self._executor.shutdown(wait=False, cancel_futures=True)
            raise
        self._unavailable = False
        self._workers = workers

    @timed('parallel.ik_wait')
    def solve(self, seeds, influencing, target, settings, audit, max_inflight=None, *, owner_solve=None):
        if self._unavailable or any(not task.done() for task in self._warmup):
            return None
        audit.checkpoint()
        generation = self._generation.value
        tasks = []
        try:
            if not all(task.result() for task in self._warmup):
                self._unavailable = True
                return None
            worker_settings = _SeedSettings(settings.ik_evaluations, settings.position_tolerance,
                                            settings.orientation_tolerance, settings.log_solver_iterations,
                                            settings.record_state, settings.state_solver_iterations,
                                            bool(getattr(audit,"performance",None)))
            capacity=max(1,min(self._workers, max_inflight if max_inflight is not None else self._workers))
            # Never queue the entire broad search in the executor. Geometry
            # preparation can temporarily reduce the available worker count.
            # Use two-seed tasks only if every available worker can stay busy.
            # The owner used to wait idle while every numerical seed crossed
            # the process boundary. Reserve the first seed for its CPU, with
            # the same deterministic audit buffer and full solve budget.
            local=seeds[0] if owner_solve is not None else None
            worker_seeds=seeds[1:] if local is not None else seeds
            size=2 if len(worker_seeds)>=2*capacity else 1
            batches=[worker_seeds[i:i+size] for i in range(0,len(worker_seeds),size)]
            ready=iter(enumerate(batches));pending={};results={}
            @timed('parallel.ik_dispatch')
            def fill():
                while len(pending)<capacity:
                    item=next(ready,None)
                    if item is None:break
                    number,batch=item
                    task=self._executor.submit(_solve_batch,generation,batch,influencing,target,worker_settings)
                    tasks.append(task);pending[task]=number
            fill()
            owner_record=None
            if local is not None:
                seed_index,seed=local
                owner_audit=_OwnerSeedAudit(audit,self._running)
                owner_record=(owner_solve(seed_index,seed,influencing,target,settings,owner_audit),owner_audit.ordered_events(),None)
            while pending:
                if not audit.pause.is_set():self._running.clear()
                audit.checkpoint();self._running.set()
                finished,_=_wait_for_seeds(pending)
                for task in finished:
                    results[pending.pop(task)]=task.result()
                fill()
            solved=[record for number in range(len(batches)) for record in results[number]]
            if owner_record is not None:solved.insert(0,owner_record)
        except PlanningError:
            raise
        except (OSError, RuntimeError) as exc:
            self._unavailable = True
            audit.emit("parallel_ik_fallback", "Numerical seed workers unavailable; continuing on the owner",
                       level="DEBUG", data={"error": type(exc).__name__})
            return None
        finally:
            self._generation.value += 1
            self._running.set()
            for task in tasks:
                task.cancel()
        if any(record is None or isinstance(record, str) for record in solved):
            audit.emit("parallel_ik_fallback", "Repeating an unfinished numerical seed search on the owner",
                       level="DEBUG")
            return None
        audit.emit("parallel_ik", "Solved independent numerical seeds concurrently", level="DEBUG",
                   data={"seeds":len(seeds),"owner_seeds":int(local is not None),
                         "worker_seeds":len(worker_seeds),"worker_batches":len(batches)})
        return _replay_seed_records(solved,audit)

    def close(self):
        self._generation.value += 1
        self._running.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
