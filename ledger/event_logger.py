import json,time,threading
from collections import deque
from pathlib import Path
class EventLedger:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.lock=threading.Lock()
        self.cache=deque(maxlen=200)
        if self.path.exists():
            with self.path.open(encoding='utf8') as f:
                for line in deque(f,maxlen=200):
                    try:self.cache.append(json.loads(line))
                    except ValueError:pass
    def append(self,event_type,payload):
        entry={'timestamp':time.time(),'event_type':event_type,'payload':payload}
        with self.lock:
            with self.path.open('a',encoding='utf8') as f:f.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n')
            self.cache.append(entry)
        return entry
    def recent(self,limit=20):
        with self.lock:return list(reversed(list(self.cache)[-limit:]))
