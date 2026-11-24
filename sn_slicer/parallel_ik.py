"""Independent numerical IK seeds. The owner keeps all physical planning."""

from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing

from .audit import PlanningError


_kinematics = _generation = _running = None


class _StoppedSeed(Exception):
    pass


class _SeedAudit:
    def __init__(self, generation):
        self.generation = generation
        self.events = []

    def checkpoint(self):
        while _generation.value == self.generation:
            if _running.wait(.05):
                return
        raise _StoppedSeed

    def record_solver_evaluation(self, value):
        self.events.append(("record_solver_evaluation", (value,), {}))

    def record_solver_result(self, value):
        self.events.append(("record_solver_result", (value,), {}))

    def emit(self, stage, message, **kwargs):
        self.events.append(("emit", (stage, message), kwargs))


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
        candidate = _kinematics._solve_seed(seed_index, seed, influencing, target, settings, audit)
    except _StoppedSeed:
        return None
    except Exception as exc:
        # Repeat on the owner if a worker cannot solve a seed. The original
        # machine/geometry exception and traceback then reach the full audit.
        return type(exc).__name__
    return candidate, audit.events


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

    def solve(self, seeds, influencing, target, settings, audit):
        if self._unavailable or any(not task.done() for task in self._warmup):
            return None
        audit.checkpoint()
        generation = self._generation.value
        tasks = []
        try:
            if not all(task.result() for task in self._warmup):
                self._unavailable = True
                return None
            for index, seed in seeds:
                tasks.append(self._executor.submit(_solve, generation, index, seed, influencing,
                                                   target, settings))
            for task in tasks:
                while not task.done():
                    if not audit.pause.is_set():
                        self._running.clear()
                    audit.checkpoint()
                    self._running.set()
                    wait((task,), timeout=.025)
            solved = [task.result() for task in tasks]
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
                   data={"seeds": len(seeds)})
        # Preserve serial seed order, original seed indices, residuals, and
        # event contexts. Only the owner can write the real audit or plan.
        candidates = []
        for candidate, events in solved:
            candidates.append(candidate)
            audit.checkpoint()
            for i, (name, args, kwargs) in enumerate(events):
                if i and i % 64 == 0:
                    audit.checkpoint()
                callback = getattr(audit, name, None)
                if callback is not None:
                    callback(*args, **kwargs)
        return candidates

    def close(self):
        self._generation.value += 1
        self._running.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
