"""Local subscription-only CLI bridge. No model SDK, secrets or fallback provider."""
import os,sys,re,time,subprocess as sp,shutil,json,hashlib,datetime as dt,concurrent.futures as cf
from pathlib import Path
ROOT=Path(__file__).resolve().parent
W=ROOT.parent/'agent-rerun'
E={k:v for k,v in os.environ.items() if not re.search('KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL|^CODEX|^OPENAI|^ANTHROPIC|^AZURE|^CLAUDE|^AWS|^GOOGLE|^GITHUB|^GH_|^MISTRAL|^GEMINI|^BEDROCK|^VERTEX',k,re.I)}
E.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',CLAUDE_CODE_DISABLE_AUTO_MEMORY='1',PYTHONUTF8='1')
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 f=p.with_suffix('.part')
 f.write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8');f.replace(p)
def read(p):return json.loads(p.read_bytes())
def sha(t):return hashlib.sha256(t.encode()).hexdigest()
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
def command(who):
 if who=='claude':
  c=shutil.which('claude')
  a=json.loads(sp.check_output([c,'auth','status'],env=E,timeout=25))
  if not (a.get('loggedIn') and a['authMethod']=='claude.ai' and a['apiProvider']=='firstParty' and a.get('subscriptionType') in ['max','pro'] and not a.get('apiKeySource')):raise RuntimeError('No verified Claude subscription')
  return [c,'-p','--safe-mode','--tools','','--strict-mcp-config','--no-session-persistence','--output-format','json','--permission-mode','dontAsk','--effort','low']
 if who!='codex':raise ValueError(who)
 c=shutil.which('codex.exe')
 if not c or shutil.which('codex.cmd'):
  c=next((Path(shutil.which('codex.cmd')).parent/'node_modules/@openai/codex/node_modules/@openai').glob('codex-win32-x64/vendor/*/bin/codex.exe'))
 status=sp.run([c,'login','status'],env=E,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=30)
 if status.returncode or b'Logged in using ChatGPT' not in status.stdout:raise RuntimeError('No ChatGPT login')
 return [str(c),'exec','--ephemeral','--skip-git-repo-check','--ignore-user-config','-c','forced_login_method="chatgpt"','-c','approval_policy="never"','-c','web_search="disabled"','-c','windows.sandbox="unelevated"','-c','model_reasoning_effort="low"','--sandbox','read-only','--disable','shell_tool','--json','-']
def ask(who,label,msg):
 d=W/'logs'/label
 msg='You are an online decision policy for local scientific replays only. No tools, file access, web, code execution or real instruments. Use only this supplied state. '+msg
 dest=d/(who+'.json')
 if dest.exists():
  j=read(dest)
  if j['request_sha256']!=sha(msg):raise RuntimeError('Recorded request differs '+label)
  return j['answer']
 work=W/'empty'/who;work.mkdir(parents=True,exist_ok=True)
 argv=command(who);t=time.monotonic()
 r=sp.run(argv,env=E,input=msg.encode(),capture_output=True,cwd=work,timeout=160)
 try:
  if who=='claude':
   a=json.loads(r.stdout)
   assert not a.get('is_error') and not a.get('permission_denials') and not r.returncode
   answer=a['result'];info=list(a.get('modelUsage',{}))
   usage={k:v for k,v in a.get('usage',{}).items() if k in ['input_tokens','output_tokens']}
  else:
   events=[json.loads(l) for l in r.stdout.splitlines() if l.strip()]
   items=[e['item'] for e in events if e.get('type')=='item.completed']
   assert not r.returncode and all(i['type'] in ['agent_message','reasoning'] for i in items)
   answer=next(i['text'] for i in reversed(items) if i['type']=='agent_message')
   info=['Codex CLI subscription default'];usage=events[-1].get('usage',{})
 except Exception:
  raise RuntimeError(who+' failed '+re.sub(r'[A-Za-z0-9_\-]{25,}','...',str(r.stderr[-400:])+str(r.stdout[-400:]))) from None
 save(dest,dict(utc=stamp(),provider=who,model=info,seconds=round(time.monotonic()-t,2),usage=usage,request=msg,request_sha256=sha(msg),answer=answer,answer_sha256=sha(answer)))
 print(stamp(),who,label,round(time.monotonic()-t,2),answer[:125],flush=True)
 return answer
