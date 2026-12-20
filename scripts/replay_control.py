"""Redis control shared by event replays and the dashboard API."""

import os
import time

import redis

PAUSE_KEY = "fraud:replay:paused"
ACTIVE_KEY = "fraud:replay:active"
LEASE_SECONDS = 30


class ReplayControl:
    def __init__(self, client):
        self.client = client

    def pause(self):
        return bool(self.client.set(PAUSE_KEY, "1", nx=True))

    def resume(self):
        return bool(self.client.delete(PAUSE_KEY))

    def paused(self):
        return bool(self.client.exists(PAUSE_KEY))

    def active_count(self):
        return self.client.zcount(ACTIVE_KEY, f"({time.time()}", "+inf")

    def heartbeat(self, session_id):
        now = time.time()
        with self.client.pipeline() as commands:
            commands.zremrangebyscore(ACTIVE_KEY, "-inf", now)
            commands.zadd(ACTIVE_KEY, {session_id: now + LEASE_SECONDS})
            commands.expire(ACTIVE_KEY, LEASE_SECONDS * 2)
            commands.execute()

    def finish(self, session_id):
        self.client.zrem(ACTIVE_KEY, session_id)


def replay_control_from_env():
    host = os.getenv("REDIS_HOST")
    if not host:
        return None
    return ReplayControl(redis.Redis(
        host=host, port=int(os.getenv("REDIS_PORT", "6379")),
        password=os.getenv("REDIS_PASSWORD") or None,
        socket_connect_timeout=2, socket_timeout=2,
    ))


class ReplayGate:
    def __init__(self, control, session_id):
        self.control = control
        self.session_id = session_id
        self.next_poll = 0
        self.next_heartbeat = 0

    def wait(self):
        while (now := time.monotonic()) >= self.next_poll:
            if now >= self.next_heartbeat:
                self.control.heartbeat(self.session_id)
                self.next_heartbeat = now + LEASE_SECONDS / 3
            if not self.control.paused():
                self.next_poll = time.monotonic() + 0.2
                return
            time.sleep(0.2)

    def finish(self):
        self.control.finish(self.session_id)
