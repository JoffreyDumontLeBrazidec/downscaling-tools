#!/usr/bin/env python3
"""runboard: compare training runs from the MLflow stores of all clusters, in a browser.

On the Mac:
    python3 runboard.py sync            # pull every host of the default profile (cordex), build, open
    python3 runboard.py sync ac mn5     # only these hosts
    python3 runboard.py                 # build and open from the last pull (no network)
    python3 runboard.py sync -p all     # another profile of hosts.json

Files (next to this script unless --data is given):
    hosts.json             ssh routes and MLflow paths per cluster (edit freely)
    collect.py             runs on the cluster (piped through ssh), prints gzip JSON
    viewer.html            the page template: all UI code (HTML, CSS, JS) lives there
    data/<profile>/<host>.json.gz   last pull per host (kept when a pull fails)
    runboard_<profile>.html         built page = viewer.html + data inlined (gzip+base64); open in any browser

Standard library only. No server, no background process.
"""
import argparse
import base64
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


def load_hosts(path):
    with open(path) as f:
        return json.load(f)


def remote_command(host, cfg, since_days, remote_timeout):
    """Command run on the cluster. Single quotes keep $USER/$HOME/globs for collect.py to expand
    there (unquoted, the Mac shell expanded them: 11 Dec bug). `timeout` stops the collect on the
    cluster when it is too slow, since killing ssh on the Mac does not."""
    q = lambda x: "'%s'" % x
    args = ["timeout", str(remote_timeout), cfg.get("python", "python3"), "-", "--host", host,
            "--since-days", str(since_days), "--find-depth", str(cfg.get("find_depth", 3))]
    for m in cfg.get("metrics", []):
        args += ["--metric", q(m)]
    return " ".join(args + [q(p) for p in cfg["paths"]])


def pull(host, cfg, since_days, data_dir, timeout, log):
    """Try each ssh route; write data/<profile>/<host>.json.gz only on success."""
    with open(os.path.join(HERE, "collect.py"), "rb") as f:
        script = f.read()
    cmd = remote_command(host, cfg, since_days, max(60, timeout - 60))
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


def load_data(data_dir, match=None):
    pat = re.compile(match, re.I) if match else None
    runs, hosts = [], []
    if not os.path.isdir(data_dir):
        return runs, hosts
    for fn in sorted(os.listdir(data_dir)):
        if not fn.endswith(".json.gz"):
            continue
        with gzip.open(os.path.join(data_dir, fn), "rt") as f:
            d = json.load(f)
        keep = [r for r in d["runs"] if not pat or
                pat.search(" ".join((r["name"], r.get("experiment", ""), r.get("store", ""))))]
        hosts.append({"host": d["host"], "collected_at": d["collected_at"],
                      "n_runs": len(keep), "errors": d.get("errors", [])[:50]})
        runs.extend(keep)
    return runs, hosts


def build(data_dir, out_path, match=None, profile=""):
    runs, hosts = load_data(data_dir, match)
    for r in runs:
        r.pop("store", None)
    with open(os.path.join(HERE, "viewer.html")) as f:
        page = f.read()
    raw = json.dumps({"runs": runs, "hosts": hosts, "built_at": int(time.time()), "profile": profile},
                     separators=(",", ":")).encode()
    # gzip + base64: about 4x smaller than plain JSON; the page inflates it with DecompressionStream
    blob = base64.b64encode(gzip.compress(raw, 6)).decode()
    page = page.replace("__RUNBOARD_DATA_B64__", blob)
    with open(out_path, "w") as f:
        f.write(page)
    print("built %s: %d runs from %d hosts" % (out_path, len(runs), len(hosts)))
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "sync"])
    ap.add_argument("hosts", nargs="*", help="hosts to sync (default: all hosts of the profile)")
    ap.add_argument("-p", "--profile", default=None, help="profile in hosts.json (default: its default_profile)")
    ap.add_argument("--config", default=os.path.join(HERE, "hosts.json"))
    ap.add_argument("--data", default=None, help="default: data/<profile>")
    ap.add_argument("--out", default=None, help="default: runboard_<profile>.html")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per host (the cluster side stops 60 s earlier)")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)

    allcfg = load_hosts(a.config)
    profile = a.profile or allcfg["default_profile"]
    if profile not in allcfg["profiles"]:
        sys.exit("unknown profile %s (known: %s)" % (profile, list(allcfg["profiles"])))
    cfg = allcfg["profiles"][profile]
    data_dir = a.data or os.path.join(HERE, "data", profile)
    out_path = a.out or os.path.join(HERE, "runboard_%s.html" % profile)
    if a.cmd == "sync":
        names = a.hosts or list(cfg["hosts"])
        unknown = [n for n in names if n not in cfg["hosts"]]
        if unknown:
            sys.exit("unknown hosts: %s (known: %s)" % (unknown, list(cfg["hosts"])))
        sync(cfg, names, data_dir, a.timeout)
    out = build(data_dir, out_path, cfg.get("match"), profile)
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
