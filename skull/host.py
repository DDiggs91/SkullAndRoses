"""Runs each bot in its own process, talking JSON over a pipe.

Separate processes mean a bot cannot read another player's discs out of memory,
and one that hangs or crashes can be killed without losing the tournament.
This is not a security sandbox: a bot can still touch the filesystem and network.
"""

import json
import multiprocessing
import os
import random
import sys
import time
import traceback

from .engine import BotFault

LOAD_TIMEOUT = 60.0


# -- child side ------------------------------------------------------------

def _load(path):
    with open(path, encoding="utf-8") as f:
        code = compile(f.read(), path, "exec")
    namespace = {"__name__": "submitted_bot", "__file__": path}
    exec(code, namespace)
    return namespace["Bot"]


def _error():
    """The current exception, without this file's own stack frames."""
    kind, exc, tb = sys.exc_info()
    while tb and tb.tb_frame.f_code.co_filename == __file__:
        tb = tb.tb_next
    return "".join(traceback.format_exception(kind, exc, tb))[-1500:]


def _serve(path, conn):
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")

    def reply(message):
        conn.send_bytes(json.dumps(message).encode())

    try:
        bot_class = _load(path)
    except BaseException:
        reply({"error": _error()})
        return
    reply({"ok": None})

    bot, history = None, []
    while True:
        try:
            message = json.loads(conn.recv_bytes())
        except (EOFError, OSError):
            return
        try:
            if "new" in message:
                args, history = message["new"], []
                random.seed(args["seed"])
                bot = bot_class(**args)
                reply({"ok": None})
            else:
                view = message["view"]
                history.extend(message["rounds"])
                view["history"] = history
                if view["phase"] == "game_over":  # optional, and its answer is unused
                    getattr(bot, "game_over", lambda view: None)(view)
                    reply({"ok": None})
                else:
                    reply({"ok": getattr(bot, view["phase"])(view)})
        except BaseException:
            reply({"error": _error()})


# -- parent side -----------------------------------------------------------

class BotProcess:
    """A bot's process, started on demand and restarted after a crash or timeout."""

    def __init__(self, path):
        self.path = path
        self.process = None

    def start(self):
        if self.process and self.process.is_alive():
            return
        context = multiprocessing.get_context("spawn")
        self.conn, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(self.path, child), daemon=True)
        self.process.start()
        child.close()
        self._receive(LOAD_TIMEOUT)

    def request(self, message, timeout):
        try:
            self.conn.send_bytes(json.dumps(message).encode())
        except OSError:
            self.kill()
            raise BotFault("bot process died")
        return self._receive(timeout)

    def _receive(self, timeout):
        try:
            if not self.conn.poll(max(timeout, 0)):
                self.kill()
                raise BotFault("out of time")
            answer = json.loads(self.conn.recv_bytes())
        except (EOFError, OSError):
            self.kill()
            raise BotFault("bot process died")
        if "error" in answer:
            raise BotFault(answer["error"])
        return answer["ok"]

    def kill(self):
        if self.process:
            self.process.kill()
            self.process.join()
            self.conn.close()
            self.process = None


class RemotePlayer:
    """One bot's seat in one game. Implements the player interface engine.py expects."""

    def __init__(self, process, seat, names, seed, budget):
        self.process = process
        self.args = {"seat": seat, "players": names, "seed": seed}
        self.time_left = budget
        self.rounds_sent = 0
        self.started = False
        self.out = False  # gave up on this bot for the rest of the game

    def decide(self, phase, view, history):
        if self.out:
            raise BotFault("bot is out of this game", record=False)
        if not self.started:
            self.started = True
            try:
                self.process.start()
                self._timed({"new": self.args})
            except BotFault:
                self.out = True
                raise
        view["players"] = self.args["players"]
        view["time_left"] = round(self.time_left, 4)
        rounds, self.rounds_sent = history[self.rounds_sent:], len(history)
        try:
            return self._timed({"view": view, "rounds": rounds})
        except BotFault:
            # An exception only costs this decision; a dead process costs the game.
            self.out = self.process.process is None
            raise

    def _timed(self, message):
        start = time.perf_counter()
        try:
            return self.process.request(message, self.time_left)
        finally:
            self.time_left -= time.perf_counter() - start
