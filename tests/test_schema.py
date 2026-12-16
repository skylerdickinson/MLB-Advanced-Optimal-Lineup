"""Old cache layouts are archived (never deleted) and re-pulled.   python3 tests/test_schema.py"""
import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
import data_pull as DP

C.CACHE = tempfile.mkdtemp()
DP.DAYS = os.path.join(C.CACHE, "days")
os.makedirs(DP.DAYS)
open(os.path.join(DP.DAYS, "done_2025-05-01.txt"), "w").write("ok")
open(os.path.join(DP.DAYS, "pa_2025-05-01.csv.gz"), "w").write("x")
assert DP.check_schema(verbose=False) is True                      # no schema file = built by an older version
assert not os.path.exists(DP.DAYS)
olds = [d for d in os.listdir(C.CACHE) if d.startswith("days_old_")]
assert len(olds) == 1 and os.path.exists(os.path.join(C.CACHE, olds[0], "pa_2025-05-01.csv.gz"))   # moved, not deleted
os.makedirs(DP.DAYS)
open(os.path.join(DP.DAYS, "done_2025-05-02.txt"), "w").write("ok")
open(os.path.join(DP.DAYS, "schema.txt"), "w").write(C.SCHEMA)
assert DP.check_schema(verbose=False) is False                     # current layout is left alone
assert DP.check_schema(verbose=False) is False
print("SCHEMA TEST PASSED")
