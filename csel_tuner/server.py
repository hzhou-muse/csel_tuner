import json
import os
import selectors
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MPIEXEC = "mpiexec"
SERVER = os.path.join(ROOT, "server", "mpisrv")


class ServerError(RuntimeError):
    pass


class Timeout(ServerError):
    def __init__(self, msg, replies=()):
        super().__init__(msg)
        self.replies = list(replies)


def warmup_sizes(max_m, step=4):
    sizes, m = [], 1
    while m <= max_m:
        sizes.append(m)
        m *= step
    return sizes


class Server:
    def __init__(self, nprocs=2, env=None, bind=("-bind-to", "core"), launcher=None,
                 max_m=1 << 24, timeout=120, log=None, warmup=("pingpong",), server=SERVER, args=()):
        self.cmd = (list(launcher) if launcher else [MPIEXEC, "-n", str(nprocs), *bind]) + \
            [server, str(max_m), *args]
        self.env = dict(os.environ, **(env or {}))
        self.max_m = max_m
        self.timeout = timeout
        self.log = open(log, "a") if log else None
        self.warmup_ops = warmup
        self.count = 0
        self.wall_us = 0.0  # sum of reported wall_us: server-side benchmark cost
        self.start()

    def start(self):
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  universal_newlines=True, env=self.env, bufsize=1)
        self.buf = b""
        self.last = time.time()     # end of the last reply: driver idle time starts here
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.p.stdout, selectors.EVENT_READ)
        self.world = self.info()
        for op in self.warmup_ops:
            self.warmup(op)

    def restart(self):
        self.kill()
        self.start()

    def request(self, **req):
        return self.request_many([req])[0]

    def readline(self, timeout, what):
        fd = self.p.stdout.fileno()
        deadline = time.time() + timeout
        while True:
            nl = self.buf.find(b"\n")
            if nl >= 0:
                line, self.buf = self.buf[:nl], self.buf[nl + 1:]
                line = line.decode(errors="replace").strip()
                if line.startswith("{"):
                    return line
                continue
            left = deadline - time.time()
            if left <= 0 or not self.sel.select(left):
                self.kill()
                raise Timeout(f"no reply in {timeout}s to: {what}")
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                raise ServerError(f"server closed its output; exit code {self.p.wait()}")
            self.buf += chunk

    def request_many(self, reqs):
        lines = [" ".join(f"{k}={v}" for k, v in r.items() if v is not None) for r in reqs]
        if self.p.poll() is not None:
            raise ServerError(f"server exited with {self.p.returncode}")
        self.p.stdin.write("".join(l + "\n" for l in lines))
        self.p.stdin.flush()
        t0 = time.time()
        reps = []
        for line, req in zip(lines, reqs):
            try:
                rep = json.loads(self.readline(self.timeout, line))
            except Timeout as e:
                if self.log:
                    self.log.flush()
                e.replies = reps
                raise
            if self.log:
                self.log.write(json.dumps({"time": t0, "req": req, "rep": rep}) + "\n")
            reps.append(rep)
        if self.log:
            self.log.flush()
        self.last = time.time()
        return reps

    def measure_many(self, reqs):
        reps = self.request_many(reqs)
        for rep in reps:
            if rep["status"] != "ok":
                raise ServerError(rep.get("msg", "error"))
            self.count += 1
            self.wall_us += rep["wall_us"]
        return reps

    def info(self):
        return self.request(op="info")

    def measure(self, **req):
        rep = self.request(**req)
        if rep["status"] != "ok":
            raise ServerError(rep.get("msg", "error"))
        self.count += 1
        self.wall_us += rep["wall_us"]
        return rep

    def warmup(self, op, **layout):
        coll = self.world.get("colls", {}).get(op)
        if coll is None:    # a server without "colls" in its info record
            coll = {"elem": 1 if op == "bcast" else 4}
        blocks = coll.get("sbuf_p") or coll.get("rbuf_p")
        cap = self.max_m // (layout.get("p", self.world.get("world_size", 1)) if blocks else 1)
        for m in [0] if coll.get("no_data") else warmup_sizes(cap):
            if m % coll["elem"]:
                continue
            self.request(op=op, m=m, batches=1, target_us=200, tag="warmup", **layout)

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()

    def close(self, wait=30):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("op=quit\n")
                self.p.stdin.close()
                self.p.wait(wait)
            except (subprocess.TimeoutExpired, OSError):
                self.kill()
        if self.log:
            self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
