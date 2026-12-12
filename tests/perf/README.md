# tests/perf

`proxy_cpu.py` measures CPU per request and TTFB overhead of the /v1 data plane (see its
docstring for the command). `baseline/python.json` is **provisional and host-specific**: it was
recorded on a shared laptop VM under load (`host.load_avg`), and `git_sha` is the checkout the
run started from, not the commit that holds the harness.

Compare data planes only by rerunning both (`VW_DATA_PLANE=python`, then the other) on the same
host in the same session. Never compare a run against this file across hosts.

CPU used by a process that is spawned and reaped inside the measured window is not counted:
`sample` reads the live process tree at the window's two ends (see its docstring).
