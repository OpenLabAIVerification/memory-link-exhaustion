import os
import runpy
import sys


def main():
    when, module, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    if when not in ("failure", "first", "checks"):
        raise SystemExit("WHEN must be failure, first or checks")
    from mcl import runlog

    if when == "checks":
        orig_meta = runlog.RunContext.write_meta

        def write_meta(self):
            orig_meta(self)
            if isinstance(self.meta.get("checks"), dict) and not os.path.exists(self.path("results.csv")):
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(137)
        runlog.RunContext.write_meta = write_meta

    orig_row = runlog.CsvLog.row

    def failing(d):
        return str(d.get("verified")) == "0" or str(d.get("answer_ok")) == "0"

    def row(self, d):
        orig_row(self, d)
        if when == "first" or (when == "failure" and failing(d)):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(137)

    runlog.CsvLog.row = row
    sys.argv = [module] + args
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
