from parse import match
from fetch import *
from concurrent.futures import ProcessPoolExecutor
from parse import lines
import datetime, json, time
def scan(day):
    for i in range(180):
        if all((P/Path(d).name).is_file() for d in source(day)):break
        time.sleep(.5)
    else:return [day,"missing"]
    try:
        first=next(line for line in lines(source(day)[0]) if line.startswith(b'BEGIN'))
        date=datetime.datetime.fromtimestamp(int(first.split()[-1]),tz=datetime.timezone.utc).date().isoformat()
        records,stats=match(day)
        obs=set((s,t,tuple(xy))for _,s,t,xy in records)
        return [*stats,len(obs),date]
    except Exception as e:return [day,str(e)]
if __name__=='__main__':
    with ProcessPoolExecutor(6)as ex:rows=list(ex.map(scan,listed))
    print('Rows',rows)
    print('Total',[sum(r[k]for r in rows if len(r)>2) for k in range(1,6)])
    (D/'inspection.json').write_text(json.dumps(rows,indent=1)+'\n')
