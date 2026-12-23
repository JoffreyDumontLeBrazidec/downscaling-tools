"""Fake training for the inline-read tests: from `start` to `end`, TOY_STEP_S seconds per step; every
TOY_EXPORT_EVERY steps writes an EMA export and last.ckpt (atomic); dies on SIGTERM like a killed srun.
Appends 'start S t', 'export S t', 'end S t' to <root>/TRAIN.log."""
import io, os, pickle, signal, sys, time, zipfile
root, run_id, start, end = sys.argv[1], sys.argv[2] or "run1", int(sys.argv[3]), int(sys.argv[4])
every = int(os.environ.get("TOY_EXPORT_EVERY", "1000"))
step_s = float(os.environ.get("TOY_STEP_S", "0"))
d = os.path.join(root, run_id)
os.makedirs(d, exist_ok=True)


def log(w, s):
    with open(os.path.join(root, "TRAIN.log"), "a") as fh:
        fh.write("{} {} {}\n".format(w, s, time.time()))


def term(*_):
    log("killed", -1)
    sys.exit(143)


signal.signal(signal.SIGTERM, term)


def ckpt(path, step, age=0):
    buf = io.BytesIO()
    pickle.dump({"global_step": step}, buf, protocol=2)
    with zipfile.ZipFile(path + ".part", "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
    os.replace(path + ".part", path)
    if age:
        t = time.time() - age
        os.utime(path, (t, t))


log("start", start)
s = start
while s < end:
    s += 1
    if step_s:
        time.sleep(step_s)
    if s % every == 0 or s == end:
        ckpt(os.path.join(d, "last.ckpt"), s, float(os.environ.get("TOY_EXPORT_AGE", "600")))
        if s % every == 0:
            ckpt(os.path.join(d, "inference-ema2000-anemoi-by_step-epoch_000-step_{:06d}.ckpt".format(s)), s,
                 float(os.environ.get("TOY_EXPORT_AGE", "600")))
            log("export", s)
log("end", s)
