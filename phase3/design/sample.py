"""Sample just the four research workers and device-wide IORegistry counters."""

import datetime, json, pathlib, plistlib, subprocess, time

pids = [pathlib.Path(f"server-{i}.pid").read_text().strip() for i in range(4)]
for _ in range(1200):
    rss = []
    for p in pids:
        s = subprocess.run(["ps", "-p", p, "-o", "rss=,comm="], stdout=subprocess.PIPE, text=True).stdout
        rss.append(int(s.split()[0]) * 1024 if "llama-server" in s else 0)
    if not any(rss):
        break
    gpu = {}
    for x in plistlib.loads(subprocess.check_output("ioreg -a -r -c IOAccelerator -d 1".split())):
        a = x.get("PerformanceStatistics", {})
        gpu.setdefault(
            x["IORegistryEntryID"],
            [a.get(k) for k in ("inUseVidMemoryBytes", "Device Utilization %", "vramFreeBytes")],
        )
    print(
        json.dumps(
            dict(
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                rss=rss,
                gpu=[gpu[k] for k in sorted(gpu)],
            )
        ),
        flush=True,
    )
    time.sleep(3)
