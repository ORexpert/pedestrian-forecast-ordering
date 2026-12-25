from pathlib import Path
import hashlib,zipfile
root=Path(__file__).resolve().parent
items=sorted(p for p in root.rglob('*') if p.is_file()and p.name!='SHA256SUMS' and not set(p.relative_to(root).parts).intersection({'local','private','banks','logs','__pycache__','.git'}))
manifest=root/'SHA256SUMS'
manifest.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root))+'\n'for p in items))
for name,files,base in [('Experiments',items+[manifest],root.parent),('Selector',[p for p in items if root/'selector' in p.parents],root)]:
    fn=root.parent/('IVC_Direct_'+name+'.zip')
    with zipfile.ZipFile(fn,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
        for p in files:z.write(p,p.relative_to(base))
    with zipfile.ZipFile(fn)as z:assert z.testzip() is None
    print(fn.name,len(files),fn.stat().st_size)
