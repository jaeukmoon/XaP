"""Start one RoboDojo simulator process (Isaac Sim 5.1, native Windows) and talk to it over RPC.

The server is the GPT-as-Policy RoboDojo bridge (`hybrid_rollout.robodojo.robodojo_server.server`).
It allows exactly one reset per process, so every episode gets a fresh simulator.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .protocol import RPCClient

SERVER_MODULE = "hybrid_rollout.robodojo.robodojo_server.server"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def read_ready(log_path):
    if not Path(log_path).is_file():
        return None
    for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "ready":
                return event
    return None


class Simulator:
    def __init__(self, python, source, bridge_source, task, eval_seed, output,
                 graphics_api="d3d12", startup_timeout_s=600, rpc_timeout_s=300):
        self.python, self.source, self.bridge_source = python, Path(source), Path(bridge_source)
        self.task, self.eval_seed, self.output = task, int(eval_seed), Path(output).resolve()
        self.graphics_api = graphics_api
        self.startup_timeout_s, self.rpc_timeout_s = startup_timeout_s, rpc_timeout_s
        self.process = self.rpc = self.log = None
        self.episode_id = None

    def command(self, port):
        cmd = [self.python, "-X", "utf8", "-m", SERVER_MODULE, "--task", self.task,
               "--output", str(self.output / "native"), "--port", str(port), "--eval-seed", str(self.eval_seed)]
        if self.graphics_api == "d3d12":
            cmd.append("--kit_args=--/app/vulkan=false")  # Vulkan RTX crashed on this PC; D3D12 works.
        return cmd

    def environment(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", OMNI_KIT_ACCEPT_EULA="YES", PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (
            self.bridge_source, self.source, self.source / "XPolicyLab", self.source / "third_party" / "curobo"))
        return env

    def __enter__(self):
        (self.output / "native").mkdir(parents=True, exist_ok=False)
        port = free_port()
        log_path = self.output / "native.log"
        self.log = log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(self.command(port), cwd=self.output, env=self.environment(),
                                        stdout=self.log, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        deadline = time.monotonic() + self.startup_timeout_s
        try:
            while read_ready(log_path) is None:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Simulator exited before ready; see {log_path}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Simulator not ready after {self.startup_timeout_s}s; see {log_path}")
                time.sleep(0.5)
            self.rpc = RPCClient("127.0.0.1", port, timeout=self.rpc_timeout_s)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def reset(self, layout):
        result = self.rpc.request("reset", seed=int(layout), source="student", policy_version="rsl")
        self.episode_id = result["episode_id"]
        return result

    def finish(self, reason, step_id):
        """Close an episode the router stopped early; the bridge records it as incomplete."""
        return self.rpc.request("finish_pilot", episode_id=self.episode_id, step_id=step_id, reason=reason)

    def outcome(self):
        path = self.output / "native" / "evaluation_outcome.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def __exit__(self, *exc):
        if self.rpc is not None:
            self.rpc.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=15)
        if self.log is not None:
            self.log.close()
        return False
