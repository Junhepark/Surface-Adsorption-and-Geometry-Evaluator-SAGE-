from __future__ import annotations

import atexit
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Lock, RLock, Thread
from typing import Callable

from .adapters.base import JobExecutor
from .orchestrator import Orchestrator
from .queue import WorkerAlreadyRunning


@dataclass(frozen=True)
class EmbeddedWorkerSnapshot:
    state: str
    processed_jobs: int
    recovered_jobs: int
    last_activity: str | None
    last_error: str | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class EmbeddedWorkerController:
    """One daemon worker owned by the Streamlit server process.

    The same cross-process lock used by the CLI worker remains authoritative,
    so opening multiple browser sessions cannot execute two jobs at once.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        executor_factory: Callable[[], JobExecutor] | None = None,
        poll_seconds: float = 1.0,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.poll_seconds = max(0.2, float(poll_seconds))
        self._executor_factory = executor_factory or self._default_executor
        self._stop = ThreadEvent()
        self._wake = ThreadEvent()
        self._state_lock = RLock()
        self._thread: Thread | None = None
        self._state = "stopped"
        self._processed_jobs = 0
        self._recovered_jobs = 0
        self._last_activity: str | None = None
        self._last_error: str | None = None

    @staticmethod
    def _default_executor() -> JobExecutor:
        from .science.workflow import SageWorkflowExecutor

        return SageWorkflowExecutor()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def start(self) -> "EmbeddedWorkerController":
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop.clear()
            self._wake.clear()
            self._state = "starting"
            self._last_error = None
            self._thread = Thread(
                target=self._run,
                name="sage-ai-embedded-worker",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))

    def wake(self) -> None:
        self._wake.set()

    def snapshot(self) -> EmbeddedWorkerSnapshot:
        with self._state_lock:
            return EmbeddedWorkerSnapshot(
                state=self._state,
                processed_jobs=self._processed_jobs,
                recovered_jobs=self._recovered_jobs,
                last_activity=self._last_activity,
                last_error=self._last_error,
            )

    def _update(self, state: str, *, error: str | None = None) -> None:
        with self._state_lock:
            self._state = state
            self._last_activity = self._now()
            self._last_error = error

    def _run(self) -> None:
        try:
            orchestrator = Orchestrator(self.data_dir)
            worker = orchestrator.worker(self._executor_factory())
        except Exception as exc:
            self._update("error", error=f"{type(exc).__name__}: {exc}")
            return

        try:
            recovered = worker.recover_interrupted()
            with self._state_lock:
                self._recovered_jobs += recovered
        except WorkerAlreadyRunning:
            # An external CLI worker is already responsible for recovery.
            self._update("external_worker")
        except Exception as exc:
            self._update("error", error=f"{type(exc).__name__}: {exc}")

        while not self._stop.is_set():
            try:
                self._update("working")
                processed = worker.run_once()
                if processed:
                    with self._state_lock:
                        self._processed_jobs += 1
                        self._last_activity = self._now()
                        self._last_error = None
                    continue
                self._update("idle")
            except WorkerAlreadyRunning:
                self._update("external_worker")
            except Exception as exc:
                self._update("error", error=f"{type(exc).__name__}: {exc}")

            self._wake.wait(self.poll_seconds)
            self._wake.clear()

        self._update("stopped")


_CONTROLLERS: dict[str, EmbeddedWorkerController] = {}
_CONTROLLERS_LOCK = Lock()


def get_embedded_worker(
    data_dir: str | Path,
    *,
    poll_seconds: float = 1.0,
) -> EmbeddedWorkerController:
    identity = str(Path(data_dir).expanduser().resolve())
    with _CONTROLLERS_LOCK:
        controller = _CONTROLLERS.get(identity)
        if controller is None:
            controller = EmbeddedWorkerController(
                identity,
                poll_seconds=poll_seconds,
            )
            _CONTROLLERS[identity] = controller
            atexit.register(controller.stop)
        return controller.start()
