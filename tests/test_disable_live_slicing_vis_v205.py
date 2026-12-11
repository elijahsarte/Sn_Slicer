"""Exercise the command-line and actual GUI control methods without Qt/VTK.

The AST extraction below only isolates the three methods from the native GUI
imports; the method bodies are executed unchanged with mocked widget/worker
boundaries. Physical slicing and replay are tested separately.
"""
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from sn_slicer import __main__ as cli
from sn_slicer.config import Settings


@pytest.mark.parametrize('args,disabled,auto_start', [
    (['model.stl'], False, True),
    (['model.stl', '--disable-live-slicing-vis'], True, True),
    (['--disable-live-slicing-vis', 'model.stl', '--open-only'], True, False),
    (['--disable-live-slicing-vis', '--demo', 'cube', '--slice-on-open'], True, True),
    (['--disable-live-slicing-vis'], True, False),
])
def test_cli_forwards_live_visualization_option(monkeypatch, args, disabled, auto_start):
    gui = ModuleType('sn_slicer.gui')
    gui.launch = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, 'sn_slicer.gui', gui)
    assert cli.main(args) == 0
    assert gui.launch.call_args.kwargs['disable_live_slicing_vis'] is disabled
    assert gui.launch.call_args.kwargs['slice_on_open'] is auto_start


def gui_method(name, **globals_):
    source = Path(__file__).resolve().parents[1] / 'sn_slicer' / 'gui.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MainWindow')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = dict(globals_, __name__="sn_slicer.gui", __package__="sn_slicer")
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), env)
    return env[name]


@pytest.mark.parametrize('disabled,replay,render', [(True, False, False), (False, False, True), (True, True, True)])
@pytest.mark.parametrize('stage,block', [('instruction', False), ('instruction_cycle', True)])
def test_event_ingestion_and_shortcut_geometry_gate(disabled, replay, render, stage, block):
    event = {'level':'INFO', 'stage':stage, 'message':'Working', 'elapsed':1.,
             'visual':{'instruction':{}}, 'data':{'index':1,'start_index':1,'count':2}, 'context':{'layer':0}}
    store = Mock()
    store.put.return_value = 4
    store.replay_view.window.return_value = (0,0,4)
    w = SimpleNamespace(_disable_live_slicing_vis=disabled, _indexed_view=False,
                        _session_finished=False, events=store, replay_events=store,
                        viewport=Mock(), visual_toggle=Mock(), log=Mock(),
                        log_model=Mock(), stats_label=Mock(), stage_label=Mock(), progress_label=Mock())
    w.visual_toggle.isChecked.return_value = True
    w.log.verticalScrollBar.return_value.maximum.return_value = 10
    w.log.verticalScrollBar.return_value.value.return_value = 10
    method = gui_method('show_event', event_blocks=lambda e:block, event_endpoint=lambda e:None,
                        display_text=lambda text:text)
    method(w, event, replay=replay)
    assert w.viewport.ingest.called is render
    assert w.viewport.paths.seek.called is (render and block)
    store.put.assert_called_once_with(event)
    w.log_model.append_position.assert_called_once_with(4)
    w.progress_label.setText.assert_called_once()
    w.stats_label.setText.assert_called_once()


@pytest.mark.parametrize('disabled', [True, False])
def test_worker_setting_does_not_overwrite_saved_preference(disabled):
    worker = Mock()
    factory = Mock(return_value=worker)
    w = Mock()
    w.document = object()
    w.worker = None
    w.settings = Settings(visual_enabled=True, record_state=True, record_replay=True)
    w.visual_toggle.isChecked.return_value = True
    w._disable_live_slicing_vis = disabled
    gui_method('start_slice', SliceWorker=factory, Settings=Settings)(w)
    actual = factory.call_args.args[2]
    assert actual.visual_enabled is not disabled
    assert actual.record_state and actual.record_replay
    assert w.settings.visual_enabled is True
    worker.start.assert_called_once()


def test_replay_toggle_does_not_reenable_worker_visuals():
    worker=Mock()
    worker.isRunning.return_value=True
    worker.audit.settings=Settings(visual_enabled=False)
    w=SimpleNamespace(_disable_live_slicing_vis=True, settings=Settings(), worker=worker, viewport=Mock())
    gui_method('toggle_visual')(w, True)
    assert w.settings.visual_enabled is True
    assert worker.audit.settings.visual_enabled is False


@pytest.mark.parametrize('disabled', [True, False])
def test_autostart_does_not_force_live_visualization_when_disabled(monkeypatch, disabled):
    """Exercise launch's actual delayed auto-start callback with no Qt imports."""
    import os
    import sn_slicer.crash
    monkeypatch.delenv('SN_SLICER_VALIDATION_DIR', raising=False)
    monkeypatch.setattr(sn_slicer.crash, 'install_crash_handler', lambda: None)
    app = Mock()
    app.exec.return_value = 0
    window = Mock()
    window.settings = Settings(visual_enabled=False)
    window.document = object()
    widget_module = Mock()
    widget_module.QApplication.instance.return_value = app
    timer = SimpleNamespace(singleShot=lambda delay, fn: fn())
    source = Path(__file__).resolve().parents[1] / 'sn_slicer' / 'gui.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'launch')
    env = dict(__name__='sn_slicer.gui', __package__='sn_slicer', W=widget_module,
               QtGui=Mock(), QtCore=SimpleNamespace(QTimer=timer), MainWindow=lambda:window,
               load_active_machine=lambda:None, os=os, sys=sys)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), env)
    assert env['launch']('model.stl', slice_on_open=True, disable_live_slicing_vis=disabled) == 0
    assert window._disable_live_slicing_vis is disabled
    assert [call.args[0] for call in window.visual_toggle.setChecked.call_args_list] == ([False] if disabled else [False, True])
    window.start_slice.assert_called_once()
