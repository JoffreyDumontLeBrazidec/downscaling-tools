#!/usr/bin/env python3
"""runboard: compare training runs from the MLflow stores of all clusters, in a browser.

On the Mac:
    python3 runboard.py sync            # pull from every host in hosts.json, then build and open
    python3 runboard.py sync ac mn5     # only these hosts
    python3 runboard.py                 # build and open from the last pull (no network)

Files (next to this script unless --data is given):
    hosts.json             ssh routes and MLflow paths per cluster (edit freely)
    collect.py             runs on the cluster (piped through ssh), prints gzip JSON
    viewer.html            the page template: all UI code (HTML, CSS, JS) lives there
    data/<host>.json.gz    last pull per host (kept when a pull fails)
    runboard.html          built page = viewer.html + data inlined; open it in any browser

Standard library only. No server, no background process.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


def load_hosts(path):
    with open(path) as f:
        return json.load(f)


def remote_command(host, cfg, since_days):
    args = [cfg.get("python", "python3"), "-", "--host", host,
            "--since-days", str(since_days), "--find-depth", str(cfg.get("find_depth", 4))]
    for m in cfg.get("metrics", []):
        args += ["--metric", "'%s'" % m]
    return " ".join(args + cfg["paths"])


def pull(host, cfg, since_days, data_dir, timeout, log):
    """Try each ssh route; write data/<host>.json.gz only on success."""
    with open(os.path.join(HERE, "collect.py"), "rb") as f:
        script = f.read()
    cmd = remote_command(host, cfg, since_days)
    for route in cfg["routes"]:
        t0 = time.time()
        try:
            p = subprocess.run(route + " " + cmd, shell=True, input=script,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        except subprocess.TimeoutExpired:
            log("%s: timeout after %ds on route: %s" % (host, timeout, route))
            continue
        err = p.stderr.decode(errors="replace").strip().splitlines()
        if p.returncode == 0 and p.stdout[:2] == b"\x1f\x8b":
            out = os.path.join(data_dir, host + ".json.gz")
            with open(out + ".tmp", "wb") as f:
                f.write(p.stdout)
            os.replace(out + ".tmp", out)
            log("%s: ok in %.0fs (%s)" % (host, time.time() - t0, err[-1] if err else ""))
            return True
        log("%s: route failed (exit %d): %s" % (host, p.returncode, " | ".join(err[-3:])))
        if p.returncode != 255:          # ssh worked, the remote side failed: other routes won't help
            break
    return False


def sync(hosts_cfg, names, data_dir, timeout):
    os.makedirs(data_dir, exist_ok=True)
    lock = threading.Lock()

    def log(msg):
        with lock:
            print(msg, flush=True)

    since = hosts_cfg.get("since_days", 120)
    threads = []
    for name in names:
        cfg = hosts_cfg["hosts"][name]
        t = threading.Thread(target=pull, args=(name, cfg, since, data_dir, timeout, log))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


def load_data(data_dir):
    runs, hosts = [], []
    if not os.path.isdir(data_dir):
        return runs, hosts
    for fn in sorted(os.listdir(data_dir)):
        if not fn.endswith(".json.gz"):
            continue
        with gzip.open(os.path.join(data_dir, fn), "rt") as f:
            d = json.load(f)
        hosts.append({"host": d["host"], "collected_at": d["collected_at"],
                      "n_runs": len(d["runs"]), "errors": d.get("errors", [])[:50]})
        runs.extend(d["runs"])
    return runs, hosts


def build(data_dir, out_path):
    runs, hosts = load_data(data_dir)
    for r in runs:
        r.pop("store", None)
    with open(os.path.join(HERE, "viewer.html")) as f:
        page = f.read()
    blob = json.dumps({"runs": runs, "hosts": hosts, "built_at": int(time.time())},
                      separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__RUNBOARD_DATA__*/null", blob)
    with open(out_path, "w") as f:
        f.write(page)
    print("built %s: %d runs from %d hosts" % (out_path, len(runs), len(hosts)))
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "sync"])
    ap.add_argument("hosts", nargs="*", help="hosts to sync (default: all in hosts.json)")
    ap.add_argument("--config", default=os.path.join(HERE, "hosts.json"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "runboard.html"))
    ap.add_argument("--timeout", type=int, default=900, help="seconds per host")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "sync":
        cfg = load_hosts(a.config)
        names = a.hosts or list(cfg["hosts"])
        unknown = [n for n in names if n not in cfg["hosts"]]
        if unknown:
            sys.exit("unknown hosts: %s (known: %s)" % (unknown, list(cfg["hosts"])))
        sync(cfg, names, a.data, a.timeout)
    out = build(a.data, a.out)
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
