"""
System Monitoring Module
=========================
System stats (CPU, RAM, disk) and query logging.
"""

import os
import json
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

QUERY_LOG_FILE = os.path.join(LOG_DIR, "query_log.jsonl")


def get_system_stats() -> Dict:
    """Get current system resource usage."""
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "ram_percent": mem.percent,
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "disk_percent": disk.percent,
        "disk_used_gb": round(disk.used / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
    }


class QueryLogger:
    """Logs each query to a JSONL file for analytics."""

    def __init__(self, log_file: str = QUERY_LOG_FILE):
        self.log_file = log_file

    def log(self, question: str, latency_ms: float, model: str, chunks_retrieved: int, success: bool = True):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "latency_ms": latency_ms,
            "model": model,
            "chunks_retrieved": chunks_retrieved,
            "success": success
        }
        try:
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.warning(f"Failed to log query: {e}")

    def get_logs(self) -> List[Dict]:
        logs = []
        if not os.path.exists(self.log_file):
            return logs
        try:
            with open(self.log_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        logs.append(json.loads(line))
        except Exception as e:
            logger.warning(f"Failed to read logs: {e}")
        return logs

    def get_performance_stats(self) -> Dict:
        """Compute aggregate performance statistics."""
        logs = self.get_logs()
        if not logs:
            return {"avg_latency_ms": 0, "p95_latency_ms": 0, "total_queries": 0, "success_rate": 0}

        latencies = [l["latency_ms"] for l in logs]
        successes = sum(1 for l in logs if l.get("success", True))

        latencies_sorted = sorted(latencies)
        p95_idx = int(len(latencies_sorted) * 0.95)

        return {
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
            "p95_latency_ms": round(latencies_sorted[min(p95_idx, len(latencies_sorted)-1)], 1),
            "total_queries": len(logs),
            "success_rate": round(successes / len(logs) * 100, 1)
        }
