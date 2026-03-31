#!/usr/bin/env python3
"""
Traffic Matrix Generator for OpenSN Ground Station Network

Generates inter-ground-station traffic following two stochastic processes:
  - Poisson process  (half of GS→GS flows)
  - Hawkes process   (other half of GS→GS flows)

Each "event" triggers a short UDP iperf3 burst from the source GS container
to the destination GS IP.  All traffic is logged inside each container:
  /tmp/gs_recv.log  — iperf3 server output (received traffic)
  /tmp/gs_sent.log  — iperf3 client output (sent traffic, one entry per burst)

On exit a summary CSV is written to ./traffic_summary_<timestamp>.csv and
the GS IP table is saved to ./gs_ip_table_<timestamp>.txt.

Usage:
    ADDR=<host> PORT=<port> python3 traffic_matrix_generator.py

Environment variables:
    ADDR             Emulator API host          (default: 127.0.0.1)
    PORT             Emulator API port          (default: 8080)
    FLOW_RATE        Avg flows/sec per GS pair  (default: 0.2)
    BURST_MBPS       Bandwidth per burst Mbit/s (default: 1)
    BURST_SEC        Duration per burst seconds (default: 1)
    CONTAINER_PREFIX Prefix prepended to instance_id for docker exec
"""

from __future__ import annotations

import csv
import os
import sys
import subprocess
import threading
import signal
import time
from datetime import datetime
from loguru import logger

# ---- path setup so we can reuse the TopoConfigurators opensn SDK ----
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TOPO_DIR = os.path.join(_SCRIPT_DIR, "..", "..", "TopoConfigurators", "Standard")
sys.path.insert(0, _TOPO_DIR)

from opensn.operator.emulator_operator import EmulatorOperator
from opensn.model.instance import Instance
from poisson_process import PoissonProcess
from hawkes_process import HawkesProcess

# ---------- configuration --------------------------------------------------
ADDR             = os.getenv("ADDR", "127.0.0.1")
PORT             = os.getenv("PORT", "8080")
FLOW_RATE        = float(os.getenv("FLOW_RATE",   "0.2"))
BURST_MBPS       = int(os.getenv("BURST_MBPS",    "1"))
BURST_SEC        = int(os.getenv("BURST_SEC",     "1"))
CONTAINER_PREFIX = os.getenv("CONTAINER_PREFIX",  "GroundStation_")

LINK_V4_KEY        = "IPV4"
TYPE_GROUND_STATION = "GroundStation"

# Hawkes parameters — α/β < 1 guarantees stationarity
HAWKES_ALPHA = 0.4
HAWKES_BETA  = 1.0
# Set μ so that E[rate] == FLOW_RATE
HAWKES_MU    = FLOW_RATE * (1.0 - HAWKES_ALPHA / HAWKES_BETA)

# In-container log paths
RECV_LOG = "/tmp/gs_recv.log"
SENT_LOG = "/tmp/gs_sent.log"

# ---------- helpers --------------------------------------------------------

def parse_ip(cidr: str) -> str:
    """'10.0.0.1/30' → '10.0.0.1'"""
    return cidr.split("/")[0]


def _run(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
    """Run a subprocess; return (returncode, stdout, stderr)."""
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except Exception as exc:
        return -1, "", str(exc)


def docker_exec(container: str, *args: str, detach: bool = False) -> int:
    cmd = ["docker", "exec"]
    if detach:
        cmd.append("-d")
    cmd.append(container)
    cmd.extend(args)
    rc, _, err = _run(cmd, timeout=max(30, BURST_SEC * 3))
    if rc != 0:
        logger.debug("docker exec {} rc={}: {}", container, rc, err.strip())
    return rc


def docker_exec_shell(container: str, shell_cmd: str, detach: bool = False) -> int:
    """Run shell_cmd inside container via bash -c."""
    cmd = ["docker", "exec"]
    if detach:
        cmd.append("-d")
    cmd += [container, "bash", "-c", shell_cmd]
    rc, _, err = _run(cmd, timeout=max(30, BURST_SEC * 3))
    if rc != 0:
        logger.debug("docker exec-shell {} rc={}: {}", container, rc, err.strip())
    return rc


# ---------- container log helpers ------------------------------------------

def init_container_logs(container: str):
    """Create/truncate the two log files inside the container."""
    docker_exec_shell(container, f"truncate -s 0 {RECV_LOG} {SENT_LOG} 2>/dev/null || true")


def start_iperf3_server(container: str):
    """
    Start iperf3 in server mode inside the container.
    Output (received-traffic stats) is appended to RECV_LOG.
    """
    # Kill any stale iperf3 process
    docker_exec(container, "pkill", "-f", "iperf3", detach=True)
    time.sleep(0.3)
    # Start server; append stdout+stderr to RECV_LOG
    docker_exec_shell(
        container,
        f"nohup iperf3 -s >> {RECV_LOG} 2>&1 &",
        detach=False,
    )


def send_burst(src_container: str, dst_ip: str, flow_type: str):
    """
    Send one UDP iperf3 burst from src_container to dst_ip.
    Appends a timestamped entry (stdout + stderr) to SENT_LOG inside the container.
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    shell_cmd = (
        f'echo "=== [{flow_type}] {ts}  {src_container} → {dst_ip} ===" >> {SENT_LOG}; '
        f'iperf3 -c {dst_ip} -u -t {BURST_SEC} -b {BURST_MBPS}M '
        f'--connect-timeout 3000 >> {SENT_LOG} 2>&1; '
        f'echo "" >> {SENT_LOG}'
    )
    return docker_exec_shell(src_container, shell_cmd)


# ---------- discovery -------------------------------------------------------

def discover_ground_stations(cli: EmulatorOperator) -> list[tuple[Instance, str]]:
    """
    Return [(instance, ip)] for every started ground station that has an IP.
    ip is the GS-side address of the GS↔satellite link.
    """
    node_map = cli.get_node_map()
    results: list[tuple[Instance, str]] = []

    for node_index in node_map:
        instance_map = cli.get_instance_map(node_index)
        link_map     = cli.get_link_map(node_index)

        for inst_id, instance in instance_map.items():
            if instance.type != TYPE_GROUND_STATION or not instance.start:
                continue

            gs_ip = None
            for link_id in instance.connections:
                if link_id not in link_map:
                    continue
                link = link_map[link_id]
                for end_idx, end_info in enumerate(link.end_infos):
                    if end_info.instance_id == inst_id:
                        addr = link.address_infos[end_idx]
                        if LINK_V4_KEY in addr:
                            gs_ip = parse_ip(addr[LINK_V4_KEY])
                        break
                if gs_ip:
                    break

            if gs_ip:
                results.append((instance, gs_ip))
            else:
                logger.warning("GS {} has no IP yet — skipped", inst_id)

    return results


def print_and_save_ip_table(gs_list: list[tuple[Instance, str]], filepath: str):
    """Print the GS IP table to stdout and save it to filepath."""
    header = f"{'#':<4}  {'instance_id':<36}  {'container_name':<40}  {'IP'}"
    lines = [header, "-" * len(header)]
    for idx, (inst, ip) in enumerate(gs_list):
        cname = CONTAINER_PREFIX + inst.instance_id
        lines.append(f"{idx:<4}  {inst.instance_id:<36}  {cname:<40}  {ip}")

    table = "\n".join(lines)
    logger.info("\n== Ground Station IP Table ==\n{}", table)

    with open(filepath, "w") as f:
        f.write(table + "\n")
    logger.info("IP table saved → {}", filepath)


# ---------- traffic matrix --------------------------------------------------

class FlowRecord:
    """Tracks per-flow metadata and event count for the final summary."""
    def __init__(self, src_container: str, src_ip: str, dst_ip: str, flow_type: str):
        self.src_container = src_container
        self.src_ip        = src_ip
        self.dst_ip        = dst_ip
        self.flow_type     = flow_type
        self.event_count   = 0
        self._lock         = threading.Lock()

    def increment(self):
        with self._lock:
            self.event_count += 1


class TrafficMatrixRunner:
    def __init__(self, cli: EmulatorOperator):
        self.cli        = cli
        self._processes: list = []
        self._records:   list[FlowRecord] = []
        self._gs_list:   list[tuple[Instance, str]] = []
        self._start_time: float = 0.0

    def _cname(self, inst: Instance) -> str:
        return CONTAINER_PREFIX + inst.instance_id

    def _make_callback(self, record: FlowRecord):
        def _on_event(event_time: float):
            record.increment()
            logger.debug(
                "[{}] #{} {} → {}",
                record.flow_type, record.event_count,
                record.src_container, record.dst_ip,
            )
            threading.Thread(
                target=send_burst,
                args=(record.src_container, record.dst_ip, record.flow_type),
                daemon=True,
            ).start()
        return _on_event

    def start(self):
        logger.info("Discovering ground stations…")
        self._gs_list = discover_ground_stations(self.cli)

        if len(self._gs_list) < 2:
            logger.error("Need ≥ 2 started GS with IPs, found {}.", len(self._gs_list))
            return

        # --- print & save IP table ---
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        ip_table_path = os.path.join(_SCRIPT_DIR, f"gs_ip_table_{ts_tag}.txt")
        print_and_save_ip_table(self._gs_list, ip_table_path)

        # --- initialise container logs & start iperf3 servers ---
        logger.info("Initialising container logs and starting iperf3 servers…")
        for inst, _ in self._gs_list:
            cname = self._cname(inst)
            init_container_logs(cname)
            start_iperf3_server(cname)
        time.sleep(1.0)

        # --- build N×(N-1) directed flow list ---
        flows: list[tuple[Instance, str, str]] = []   # (src_inst, src_ip, dst_ip)
        for i, (src_inst, src_ip) in enumerate(self._gs_list):
            for j, (dst_inst, dst_ip) in enumerate(self._gs_list):
                if i != j:
                    flows.append((src_inst, src_ip, dst_ip))

        total         = len(flows)
        poisson_count = total // 2
        hawkes_count  = total - poisson_count
        logger.info(
            "Traffic matrix: {} flows ({} Poisson + {} Hawkes)",
            total, poisson_count, hawkes_count,
        )

        # --- launch one process per flow ---
        self._start_time = time.monotonic()
        for idx, (src_inst, src_ip, dst_ip) in enumerate(flows):
            cname     = self._cname(src_inst)
            ftype     = "Poisson" if idx % 2 == 0 else "Hawkes"
            record    = FlowRecord(cname, src_ip, dst_ip, ftype)
            self._records.append(record)

            cb = self._make_callback(record)
            if ftype == "Poisson":
                proc = PoissonProcess(rate=FLOW_RATE, callback=cb)
            else:
                proc = HawkesProcess(mu=HAWKES_MU, alpha=HAWKES_ALPHA,
                                     beta=HAWKES_BETA, callback=cb)
            self._processes.append(proc)
            proc.start()

        logger.info("All {} generators running. Press Ctrl+C to stop.", total)

    def stop(self):
        """Stop all generators and write the summary CSV."""
        elapsed = time.monotonic() - self._start_time if self._start_time else 0

        logger.info("Stopping {} generators…", len(self._processes))
        for proc in self._processes:
            proc.stop()
        self._processes.clear()

        self._save_summary(elapsed)

    def _save_summary(self, elapsed_sec: float):
        if not self._records:
            return

        ts_tag   = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(_SCRIPT_DIR, f"traffic_summary_{ts_tag}.csv")

        total_events = sum(r.event_count for r in self._records)
        poisson_events = sum(r.event_count for r in self._records if r.flow_type == "Poisson")
        hawkes_events  = sum(r.event_count for r in self._records if r.flow_type == "Hawkes")

        logger.info(
            "\n== Traffic Summary ==\n"
            "  Duration  : {:.1f} s\n"
            "  Flows     : {} ({} Poisson / {} Hawkes)\n"
            "  Events    : {} total  ({} Poisson / {} Hawkes)\n"
            "  Throughput: {:.3f} events/s",
            elapsed_sec,
            len(self._records),
            sum(1 for r in self._records if r.flow_type == "Poisson"),
            sum(1 for r in self._records if r.flow_type == "Hawkes"),
            total_events, poisson_events, hawkes_events,
            total_events / elapsed_sec if elapsed_sec > 0 else 0,
        )

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "src_container", "src_ip", "dst_ip",
                "flow_type", "event_count", "elapsed_sec", "avg_rate_per_s",
            ])
            for r in self._records:
                avg = r.event_count / elapsed_sec if elapsed_sec > 0 else 0
                writer.writerow([
                    r.src_container, r.src_ip, r.dst_ip,
                    r.flow_type, r.event_count,
                    f"{elapsed_sec:.1f}", f"{avg:.4f}",
                ])

        logger.info("Summary CSV saved → {}", csv_path)
        logger.info(
            "\nTo view in-container logs after this run:\n"
            "  docker exec <container_name> cat {recv}   # received traffic\n"
            "  docker exec <container_name> cat {sent}   # sent traffic",
            recv=RECV_LOG, sent=SENT_LOG,
        )


# ---------- main ------------------------------------------------------------

def main():
    logger.info("Connecting to emulator at {}:{}", ADDR, PORT)
    try:
        cli = EmulatorOperator(ADDR, PORT)
    except Exception as exc:
        logger.error("Cannot connect to emulator: {}", exc)
        sys.exit(1)

    runner = TrafficMatrixRunner(cli)

    def _shutdown(sig, frame):
        logger.info("Received signal {}, shutting down…", sig)
        runner.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    runner.start()

    while True:
        time.sleep(10)


if __name__ == "__main__":
    main()
