"""Re-run the numerical worker with archived actions, without invoking either CLI."""
from host import run,read,ROOT
import sys
name=sys.argv[1]
d=ROOT/'records'/'runs'/name
req=read(d/'request.json')
def archived(name,v,req):
 step=v['step']
 assert v==read(d/f'step{step}.json'),('different observations',step)
 return read(d/f'actions{step}.json')
actual=run(name,req,archived)
expected=read(d/'results.json')
def index(rows):return {(r['id'],r['arm']):r for r in rows}
assert index(actual)==index(expected),'Numerical trajectories differ from the archive'
print(name,len(actual),'trajectories matched including all candidate actions, observations and decisions.')

