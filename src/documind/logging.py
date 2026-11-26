"""Yapılandırılmış (structured) loglama.

`log.info("llm_call", tokens=120, latency_s=0.8)` gibi anahtar=değer loglarız.
Prod'da JSON çıktı verir; böylece Grafana/Datadog gibi araçlar alanları sorgulayabilir.
"""

import logging

import structlog

from documind.config import get_settings


def setup_logging() -> None:
    s = get_settings()
    renderer = (
        structlog.processors.JSONRenderer() if s.log_json else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,  # istek id'si gibi bağlamı her loga ekler
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[s.log_level.upper()]
        ),
    )
