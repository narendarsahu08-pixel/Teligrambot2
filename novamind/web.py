"""Flask health endpoint and self-ping (keeps Render's free web service awake).

Render's free web services sleep after ~15 minutes without INBOUND web traffic. The Telegram bot
itself only makes outbound requests, so this module provides the inbound traffic: a public
``/health`` route (also useful for UptimeRobot) and a thread that pings our own public URL.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional

import requests
from flask import Flask

from novamind.config import Config

logger = logging.getLogger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def home():
        return "Bot is alive!"

    @app.route("/health")
    def health():
        return "ok"

    return app


def run_flask(port: int) -> None:
    app = create_app()
    app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)


def self_ping_loop(
    url: Optional[str],
    interval: float = 600.0,
    initial_delay: float = 60.0,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Ping our own public URL every ``interval`` seconds. UptimeRobot should stay enabled too."""
    if not url:
        logger.info("RENDER_EXTERNAL_URL not set - self-ping disabled.")
        return
    stop = stop_event or threading.Event()
    if stop.wait(initial_delay):
        return
    target = url.rstrip("/") + "/health"
    while not stop.is_set():
        try:
            response = requests.get(target, timeout=30)
            logger.info("Self-ping OK (%s)", response.status_code)
        except requests.RequestException as exc:
            logger.warning("Self-ping failed (%s)", type(exc).__name__)
        stop.wait(interval)


def start_web_threads(config: Config) -> List[threading.Thread]:
    threads = [
        threading.Thread(target=run_flask, args=(config.port,), name="flask", daemon=True),
        threading.Thread(
            target=self_ping_loop, args=(config.render_external_url,), name="self-ping", daemon=True
        ),
    ]
    for thread in threads:
        thread.start()
    return threads
