"""What the service tells Prometheus."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from fundusq.drift import JUDGED, MEASURES, Judgement
from fundusq.grades import GRADES

SECONDS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10)


class Meters:
    def __init__(self, version: str, watching: bool) -> None:
        # Not the shared registry, so that a test can start the service more than once.
        self.registry = CollectorRegistry()

        def make[T](kind: type[T], name: str, text: str, labels: tuple[str, ...] = ()) -> T:
            return kind(f"fundusq_{name}", text, labels, registry=self.registry)  # type: ignore[call-arg]

        self._requests = make(Counter, "requests", "Photos sent, by status", ("status",))
        self._grades = make(Counter, "grades", "Grades given", ("grade",))
        self._seconds = Histogram(
            "fundusq_seconds", "Time for one photo", buckets=SECONDS, registry=self.registry
        )
        self._measure = make(Gauge, "drift", "Drift of the last photos", ("measure", "signal"))
        self._limit = make(Gauge, "drift_limit", "Alert limit", ("measure", "signal"))
        self._alert = make(Gauge, "drift_alert", "1 if any signal is over", ("measure",))
        self._judged = make(Counter, "windows_judged", "Windows compared with the reference")
        make(Gauge, "model", "The live version", ("version",)).labels(version).set(1)
        make(Gauge, "watching", "1 if drift limits are loaded").set(watching)
        for grade in GRADES:  # so that a grade never given shows as 0
            self._grades.labels(grade)
        for status in ("200", "500"):
            self._requests.labels(status)
        if watching:
            for name in MEASURES:
                self._alert.labels(name).set(0)

    def request(self, status: int, seconds: float) -> None:
        self._requests.labels(str(status)).inc()
        self._seconds.observe(seconds)

    def grade(self, grade: str) -> None:
        self._grades.labels(grade).inc()

    def judged(self, found: Judgement) -> None:
        self._judged.inc()
        for name in MEASURES:
            pairs = zip(JUDGED[name], found.values[name], found.thresholds[name], strict=True)
            for signal, value, limit in pairs:
                self._measure.labels(name, signal).set(value)
                self._limit.labels(name, signal).set(limit)
            self._alert.labels(name).set(bool(found.over(name)))
