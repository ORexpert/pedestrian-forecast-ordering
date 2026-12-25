"""Offline reconstruction of IVC-specific SDD replay caches. Never run on downloaded model outputs."""
from pathlib import Path
import argparse, hashlib, csv, io, os, pickle, json
import numpy as np

BASE = Path(__file__).resolve().parent
def sha(b):
    return hashlib.sha256(b).hexdigest()

def ensure(test, what):
    if not test:
        raise ValueError(what)

class Options(dict):
    pass

class Arrays(pickle.Unpickler):
    # Old MoFlow batches also serialize an EasyDict of arguments.
    def find_class(self, module, name):
        safe = {('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
                ('numpy.core.multiarray', 'scalar'): np.core.multiarray.scalar,
                ('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
                ('easydict','EasyDict'): Options}
        if (module,name) not in safe:
            raise pickle.UnpicklingError('Unexpected serialized class')
        return safe[module,name]

def read(path, digest):
    buf = path.read_bytes()
    ensure(sha(buf) == digest, 'Input digest differs for '+path.name)
    return Arrays(io.BytesIO(buf)).load()

def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def join(raw, pec, dd, groups):
    # Same 20 positions can occur for multiple tracks. Match ID and frame too.
    def record(row):
        pos = row[:,2:]*100
        ensure(np.max(abs(pos-np.rint(pos))) < 1.e-6, 'Pixel precision mismatch')
        return (np.rint(pos).astype('<i8').tobytes(), row[:,:2].astype('<f8').tobytes())
    lookup = {record(r):i for i,r in enumerate(pec)}
    ensure(len(lookup)==len(pec)==2829, 'Non-unique PECNet keys')
    with groups.open() as fp:
        group = list(csv.DictReader(fp))
    video = np.repeat(np.arange(len(group)),[int(r['n']) for r in group])
    names = np.array([r['group'] for r in group])
    ensure(len(video)==2829 and len(names)==17, 'Unexpected video groups')
    ix, scales, labels = [], [], []
    for file in sorted((raw/'test').glob('*.txt')):
        tracks = np.loadtxt(file).reshape(-1,20,4)
        for first in np.unique(tracks[:,0,0]):
            members = tracks[tracks[:,0,0]==first]
            if len(members)<2:
                continue
            for row in members[np.argsort(members[:,0,1])]:
                scale = dd[3][len(ix)]
                tr = row[:,[1,0,2,3]].copy()
                tr[:,2:] *= scale
                j = lookup[record(tr)]
                ensure(names[video[j]]==file.stem, 'Scene labels differ')
                ix.append(j)
                labels.append(file.stem)
                scales.append(scale)
    ix = np.asarray(ix)
    labels = np.asarray(labels)
    scales = np.asarray(scales)
    ensure(len(np.unique(ix))==len(ix)==1357, 'Unexpected join count')
    np.testing.assert_array_equal(labels, np.repeat(dd[4],dd[1]))
    np.testing.assert_allclose(pec[ix,:,2:],dd[0]*scales[:,None,None],atol=1.e-8,rtol=0)
    return ix,video,scales,labels

def mf_dist(root, pec, ix, manifest):
    raw = read(root/'upstream/data/sdd/original/sdd_test.pkl',
               '30ae0b4a32ce761bad2b56f291ff148b0982cfd2d0fce99e60d5dbdc4dd23a79')
    src = np.stack([np.concatenate([r[0],r[1]]) for r in raw])
    np.testing.assert_array_equal(src,pec[:,:,2:].astype('float32'))
    pins = {Path(x.split()[1]).name:x.split()[0] for x in manifest.read_text().splitlines()
            if 'moflow/replay/samples/' in x}
    ensure(len(pins)==3,'Missing native teacher sample digests')
    outputs = [read(root/'replay/samples'/n,pins[n])['y_pred_data'][:,:,0] for n in sorted(pins)]
    delta = src[:,6]-src[:,7]
    a = np.arctan(delta[:,1]/(delta[:,0]+1.e-5))
    a = np.where(delta[:,0]<0, a+np.pi, a)
    c,s = np.cos(a),np.sin(a)
    inverse = np.stack((c,s,-s,c),1).reshape(-1,2,2)
    px = np.concatenate(outputs).astype(float)@inverse[:,None] + src[:,None,7:8]
    return np.linalg.norm(px[ix]-pec[ix,None,8:,2:],axis=-1)

def dd_dist(z, identifiers, xy, scale):
    lookup = {key:i for i,key in enumerate(z['source'])}
    ensure(len(lookup)==len(z['source'])==1357,'Ambiguous DD-MDN keys')
    ix = [lookup[k] for k in identifiers]
    a = z['rotation'][ix]
    c,s = np.cos(a),np.sin(a)
    inv = np.stack((c,-s,s,c),1).reshape(-1,2,2)
    met = z['paths'][ix]
    px = (met@inv[:,None])*scale[:,None,None,None]+xy[:,None,7:8]
    np.testing.assert_allclose((z['truth'][ix]@inv)*scale[:,None,None],
                               xy[:,8:]-xy[:,7:8],atol=.001,rtol=0)
    return dict(distances=np.linalg.norm(px-xy[:,None,8:],axis=-1),paths_m=met,paths_px=px)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ivc','external','pec','confidence','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    if args.out.exists():
        raise FileExistsError('Specify a new output directory')
    ddroot=args.external/'ddmdn'
    dd=read(ddroot/'data/benchmarks/sdd/pkl/sdd_test.pkl',
            '2aa52d64405b20bda35fb725dd8cdb64426096f85f26634bb825e5aa9b227f4f')
    pec=np.asarray(read(args.pec,
        '204834ff53f78707f8758b429c1b8a0dabf80c337fc5a3aed84fc333a494a2fe')[0][0])
    ix,video,scales,labels=join(args.external/'nmrf/upstream/preprocess/raw_data/sdd',
                               pec,dd,args.ivc/'Correction/PCCSNet/sdd_groups.csv')
    mask=arrays(args.ivc/'DDMDN/masks/sdd.npz')
    ids=mask['source']
    np.testing.assert_array_equal(mask['id'],np.arange(1357))
    np.testing.assert_array_equal([k.rsplit('_',2)[0] for k in ids],labels)
    ensure((~mask['branch']).sum()==985,'Unexpected heading eligibility mask')
    first=arrays(ddroot/'capture_rows.npz')
    later=arrays(args.confidence)
    if 'probs' not in later:
        later['probs']=later['weights']
    later={k:later[k] for k in ('source','probs','paths','truth','rotation','native_px')}
    for k in ('source','truth','rotation'):
        np.testing.assert_array_equal(first[k],later[k])
    ddold=dd_dist(first,ids,pec[ix,:,2:],scales)
    new=dd_dist(later,ids,pec[ix,:,2:],scales)
    np.testing.assert_allclose(new['paths_m'],ddold['paths_m'],rtol=0,atol=2.e-5)
    lut={s:i for i,s in enumerate(later['source'])}
    new['probs']=later['probs'][[lut[key]for key in ids]]
    mf=mf_dist(args.external/'moflow',pec,ix,args.ivc/'Correction/plans/pickles.sha256')
    group=dict(video=video[ix],scale=scales.astype('float32'))
    files={'local_sdd/DD-MDN.npz':dict(distances=ddold['distances'],**group),
           'local_sdd/MoFlow.npz':dict(distances=mf,**group),
           'local_sdd/ddmdn/capture_rows.npz':later,
           'local_sdd/ddmdn/new.npz':new,
           'access/3_selection/recheck.npz':dict(ix=ix,video=video)}
    expected=json.loads((BASE/'arrays.json').read_text())
    for f,z in files.items():
        for key,x in z.items():
            ensure(sha(x.tobytes())==expected[f][key], 'Historical array mismatch in '+f+' / '+key)
    args.out.mkdir(parents=True)
    for f,z in files.items():
        dest=args.out/f
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**z)
    print('Verified 1,357 unique joins, 985 eligible windows and all 18 reconstructed arrays.')

if __name__=='__main__':
    main()
