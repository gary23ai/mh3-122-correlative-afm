from clients import *
def run(name,req,decide):
 task=req['task'];num={'tem':'1.28','afm':'1.22'}[task]
 project=ROOT.parent;fw=project
 rep=project/'data'
 fw=Path(os.environ.get('MIC_TASK_'+num.replace('.',''),fw)).resolve()
 rep=Path(os.environ.get('MIC_DATA_122',rep)).resolve()
 if not (fw/'src').exists() or task=='afm' and not rep.is_dir():raise RuntimeError('Set MIC_TASK_122 and MIC_DATA_122 or MIC_TASK_128 as described in README.')
 (W/'cache').mkdir(parents=True,exist_ok=True)
 wd=W/'runs'/name;wd.mkdir(parents=True,exist_ok=True)
 save(wd/'request.json',req)
 cmd=['docker','run','--rm','-i','--network','none','--cpus','7','--memory','11g','--cap-drop','ALL','--security-opt=no-new-privileges','-v',str(fw)+':/task:ro','-v',str(ROOT)+':/agent:ro','-v',str(W/'cache')+':/cache','-e','PYTHONPATH=/agent:/task/extension:/task/src','-e','MH122_DATA=/data']
 if task=='afm':cmd+=['-v',str(rep)+':/data:ro']
 cmd+=['microscopy-local17:cpu','python','/agent/worker.py']
 print(stamp(),name,'launch',flush=True)
 with (wd/'stderr.txt').open('w') as log:
  proc=sp.Popen(cmd,env=E,text=True,encoding='utf8',stderr=log,stdout=sp.PIPE,stdin=sp.PIPE)
  try:
   print(json.dumps(req),file=proc.stdin,flush=True)
   for line in proc.stdout:
    v=json.loads(line)
    if 'finished' in v:
     assert proc.wait(timeout=25)==0
     save(wd/'results.json',v['finished'])
     print(stamp(),name,'done',flush=True)
     return v['finished']
    print(stamp(),name,'decision',v['step'],{a:len(d) for a,d in v['batch'].items()},flush=True)
    save(wd/f"step{v['step']}.json",v)
    acts=decide(name,v,req)
    save(wd/f"actions{v['step']}.json",acts)
    print(json.dumps(acts),file=proc.stdin,flush=True)
   raise RuntimeError((wd/'stderr.txt').read_text()[-900:])
  finally:
   proc.stdin.close()
   if proc.poll() is None:proc.wait(timeout=30)
if __name__=='__main__':
 r=run('tem-check',dict(task='tem',seed=88167,noise=88100,n=2,arms=['fixed','matrix','rule']),None)
 print([(x['arm'],x['images'],x['end']) for x in r])

