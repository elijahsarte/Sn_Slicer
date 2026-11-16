"""Numerical simulation process entry point, isolated from Qt's VTK renderer."""


def simulate_in_process(connection, cancelled, program, reference, pitch):
    import numpy as np
    import trimesh

    from .audit import PlanningError
    from .simulation import simulate_program

    def checkpoint():
        if cancelled.is_set():
            raise PlanningError('SIM_CANCELLED', 'Print simulation cancelled')

    def progress(message, fraction):
        connection.send(('progress', (message, fraction)))

    try:
        mesh = None if reference is None else trimesh.Trimesh(reference[0], reference[1], process=False)
        result = simulate_program(program, mesh, pitch, checkpoint=checkpoint, progress=progress)
        connection.send(('result', {'machine': result.machine.model_dump(), 'joints': result.joints,
            'times': result.times, 'beads': result.beads, 'vertices': np.asarray(result.mesh.vertices),
            'faces': np.asarray(result.mesh.faces), 'metrics': result.metrics}))
    except Exception as exc:
        connection.send(('failure', f'{type(exc).__name__}: {exc}'))
    finally:
        connection.close()
