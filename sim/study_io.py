"""Atomic local experiment files."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os

def read(p):return json.loads(Path(p).read_text())
def put(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name('.'+p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');os.replace(tmp,p)

def put_text(p,text):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(text);os.replace(tmp,p)

def stamp():return datetime.now(timezone.utc).isoformat()
