"""The background worker: runs a task off the main thread and reports its outcome
before run_until_finished() returns."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication

from treeaibox.gui import Worker


@pytest.fixture(scope="module", autouse=True)
def app():
    yield QCoreApplication.instance() or QCoreApplication([])


def test_result_is_reported_before_the_call_returns():
    outcome = []
    worker = Worker(lambda a, b: a + b, 2, b=3)
    worker.done.connect(lambda ok, result: outcome.append((ok, result)))
    worker.run_until_finished()
    assert outcome == [(True, 5)]
    assert not worker.isRunning()


def test_a_failing_task_reports_its_error():
    outcome, errors = [], []
    worker = Worker(lambda: 1 / 0)
    worker.done.connect(lambda ok, result: outcome.append((ok, result)))
    worker.errorOccurred.connect(errors.append)
    worker.run_until_finished()
    assert outcome == [(False, None)]
    assert errors == ["division by zero"]
