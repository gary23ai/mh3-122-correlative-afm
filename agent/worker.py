"""Run inside the same network-disconnected environment as each original solution."""
import json,sys,contextlib,importlib
from pathlib import Path
protocol=sys.stdout
def send(d):print(json.dumps(d,separators=(',',':'),allow_nan=False),file=protocol,flush=True)
def exchange(t,batch):
 send({'step':t,'batch':batch})
 return json.loads(sys.stdin.readline())
with contextlib.redirect_stdout(sys.stderr):
 req=json.loads(sys.stdin.readline())
 data=importlib.import_module(req['task']).run(req,exchange)
 send({'finished':data})

