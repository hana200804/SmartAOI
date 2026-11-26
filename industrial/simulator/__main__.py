"""Run the simulated PLC and conveyor as a standalone command."""

from __future__ import annotations

import argparse
import logging
from threading import Event

from industrial.plc.register_map import DEFAULT_SIM_HOST, DEFAULT_SIM_PORT
from industrial.simulator.plc_simulator import PlcSimulator


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartAOI SIMULATED PLC and conveyor")
    parser.add_argument("--host", default=DEFAULT_SIM_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_SIM_PORT)
    parser.add_argument("--cycle", type=float, default=1.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger(__name__)
    simulator = PlcSimulator(args.host, args.port, args.cycle)
    simulator.start()
    try:
        wait = Event()
        while not wait.wait(2):
            logger.info("SIMULATED PLC counters %s", simulator.stats())
    except KeyboardInterrupt:
        pass
    finally:
        simulator.stop()


if __name__ == "__main__":
    main()
