import sys,time,ctypes as ct,os
from pathlib import Path
sys.path[0]=str(Path.cwd())
src=Path('runner.py').read_text()
trace=ct.CDLL(str(Path('profile4/activity.so').resolve()))
trace.start_trace.argtypes=[ct.c_char_p]
t=time.monotonic_ns
ticks=[]
def edit(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
edit('    start=time.time()', '''    if not cap: assert trace.start_trace(os.fsencode(out))==0
    start=time.time()''')
edit('        batch=live.schedule()', '''        tb=t()
        batch=live.schedule()''')
edit('            logits=handler.forward','            td=t()\n            logits=handler.forward')
edit('            capture.stage(n,logits)','            tl=t()\n            capture.stage(n,logits)')
edit('        tokens=logits.argmax','        tt=t()\n        tokens=logits.argmax')
edit('        if not cap:capture.ready(n,ids,offsets)','''        if not cap:
            tr=t()
            capture.ready(n,ids,offsets)
            ticks.append((tb,td,tl,tt,tr,n,sum(offsets),max(offsets)))''')
edit('    capture.close()', '''    if not cap:
        rc=trace.stop_trace()
        save('ticks.json',dict(ticks=ticks,rc=rc,finish=tend))
        model.misses[:n].cpu().numpy().tofile(out/'layer_miss.i32')
    capture.close()''')
edit('    if dyn:handler.finish()', '''    tend=t()
    if dyn:handler.finish()''')
exec(compile(src,'runner.py','exec'))
