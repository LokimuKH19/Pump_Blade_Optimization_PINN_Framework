"""Windows entry point for the integrated pump workflow."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "PumpHarness" / "program"


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["demo", "check", "studio", "monitor", "data", "geometry"])
    parser.add_argument("--input", type=Path, help="blade_params.json for geometry validation")
    args = parser.parse_args()
    if args.action in ("studio", "monitor", "data", "check"):
        entry = {"data": "fetch_data.py", "check": "check.py"}.get(args.action, "launch.py")
        cmd = [sys.executable, "-X", "utf8", str(PROGRAM / entry)]
        if entry == "launch.py":
            cmd.append(args.action)
        return subprocess.call(cmd, cwd=PROGRAM)

    # Give the offline CLI its own database and keep the web queue untouched.
    os.environ["PUMP_OFFLINE_DEMO"] = "1"
    sys.path.insert(0, str(PROGRAM / "SurrogateModels" / "PumpStudio"))
    import common
    import physics
    import cad_preview
    if args.action == "geometry":
        blade = common.read(args.input) if args.input else physics.base(1)
        physics.validate(blade)
        _, audit = cad_preview.compute(blade)
        print(common.dump(audit))
        return 0

    import engine
    common.init()
    cfg = dict(method="KRR", device="cpu", optimizer="NSGA-II", pop=4, gens=1,
               source="similar", comparison=True, auto=False, minHead=0.14)
    job = engine.enqueue(engine.DEMO, cfg, "CPU demonstration")
    engine.execute(job)
    row = common.sql("select status, step, detail from jobs where id=?", job)[0]
    print(common.dump(row))
    output = common.HOME / "runs" / job / "report.pdf"
    if row["status"] != "complete" or not output.is_file():
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
