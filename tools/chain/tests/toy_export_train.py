"""Fake training for the read-on-export tests: from `start`, adds `inc` steps; writes an export
<root>/<run>/inference-ema2000-anemoi-by_step-epoch_000-step_<S6>.ckpt every $TOY_EXPORT_EVERY steps (backdated by
$TOY_EXPORT_AGE s, default 600, so it is old enough at once), sleeping $TOY_SLEEP s after each, then last.ckpt."""
import io, os, pickle, sys, time, zipfile
root, run_id, start, inc = sys.argv[1], sys.argv[2] or "run1", int(sys.argv[3]), int(sys.argv[4])
every = int(os.environ.get("TOY_EXPORT_EVERY", "1000"))
d = os.path.join(root, run_id)
os.makedirs(d, exist_ok=True)


def ckpt(path, step):
    buf = io.BytesIO()
    pickle.dump({"global_step": step}, buf, protocol=2)
    with zipfile.ZipFile(path + ".part", "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
    os.replace(path + ".part", path)


for s in range(start + 1, start + inc + 1):
    if s % every == 0:
        p = os.path.join(d, "inference-ema2000-anemoi-by_step-epoch_000-step_{:06d}.ckpt".format(s))
        ckpt(p, s)
        t = time.time() - float(os.environ.get("TOY_EXPORT_AGE", "600"))
        os.utime(p, (t, t))
        with open(os.path.join(root, "TRAIN.log"), "a") as fh:
            fh.write("export {} {}\n".format(s, time.time()))
        time.sleep(float(os.environ.get("TOY_SLEEP", "0")))
ckpt(os.path.join(d, "last.ckpt"), start + inc)
with open(os.path.join(root, "TRAIN.log"), "a") as fh:
    fh.write("end {} {}\n".format(start + inc, time.time()))
