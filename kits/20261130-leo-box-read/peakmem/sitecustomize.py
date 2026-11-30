# Prints the CUDA peak memory of this python process at exit (1-GPU box read kit, 30 Nov 2026).
import atexit, os, sys


def _peak():
    t = sys.modules.get("torch")
    if t is None:
        return
    try:
        if t.cuda.is_available() and t.cuda.is_initialized():
            print(f"[peakmem] pid={os.getpid()} max_allocated_GB={t.cuda.max_memory_allocated() / 1e9:.2f} "
                  f"max_reserved_GB={t.cuda.max_memory_reserved() / 1e9:.2f}", flush=True)
    except Exception as exc:  # never break the job on the report
        print(f"[peakmem] error {exc!r}", flush=True)


atexit.register(_peak)
