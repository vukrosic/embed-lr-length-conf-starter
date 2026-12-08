"""Run a grid on a rented CPU server: at most 2 of our trainers, nice 10, one thread, launch only while 1-min load < 3."""
import json, os, subprocess, sys, time
grid, out = sys.argv[1], sys.argv[2]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 540
ROOT = "/root/embed-lr-length-starter"
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
done = set()
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["tag"])
        except Exception: pass
todo = [j for l in open(grid) if l.strip() for j in [json.loads(l)] if j["tag"] not in done]
print(len(todo), "to run", flush=True)
t0, run = time.time(), []
while (todo and time.time() - t0 < limit) or run:
    run = [p for p in run if p.poll() is None]
    if todo and len(run) < 2 and os.getloadavg()[0] < 3 and time.time() - t0 < limit:
        j = todo.pop(0); a = j["args"]
        argv = []
        for k, v in a.items():
            if k == "data": v = f"{ROOT}/data/{v}"
            argv += ["--" + k, str(v)]
        cmd = ["nice", "-n", "10", "/opt/venv/bin/python", f"{ROOT}/testbed/train.py"] + argv + ["--tag", j["tag"], "--out", out, "--device", "cpu", "--threads", "1"]
        run.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
        time.sleep(3)
    else:
        time.sleep(2)
print(f"left {len(todo)}, {time.time()-t0:.0f} s", flush=True)
