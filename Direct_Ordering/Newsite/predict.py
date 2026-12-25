"""Infer only from the eight stored observations and the original PCCSNet assets."""
from pathlib import Path
import os,sys,hashlib,time,json
import numpy as np
import torch
D=Path(__file__).resolve().parent
W=Path(os.environ['W']).resolve()
sys.path.insert(0,str(W/'src'))
from models.components import PCCSNet
from utils.utility import get_modality
from utils.data_process import rotate_trajectory,transform_trajectory
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
load=torch.load
def weights_only(filename,*args,**kwargs):
    assert Path(filename).resolve().is_relative_to(W/'saved_models/ethucy')
    return load(filename,*args,weights_only=True,map_location='cpu',**kwargs)
torch.load=weights_only
@torch.no_grad()
def infer(past,folder):
    assert past.shape==(len(past),8,2) and np.isfinite(past).all()
    labels=np.load(folder/'cluster_result.npy',allow_pickle=False)
    memory=np.load(folder/'memory.npy',allow_pickle=False)
    net=PCCSNet(n_cluster=200,num_layer=3)
    net.load_models(folder)
    # The archived implementation hardcodes .cuda() on the recurrent zero states.
    # Supply identical shapes and dtype on the CPU, leaving the recurrent modules intact.
    for layer,directions in ((net.encoder_obs,2),(net.encoder_pre,2),(net.decoder.decoder,1)):
        def hidden(batch_size,l=layer,d=directions):
            return tuple(torch.zeros(l.num_layer*d,batch_size,l.hidden_size) for _ in range(2))
        layer.initHidden=hidden
    net.eval()
    modalities=get_modality(torch.from_numpy(memory),labels,200)
    z=torch.from_numpy(rotate_trajectory(past-past[:,:1],sep=8)).float()
    states=torch.cat([net.gen_encoding(block,None,for_training=False)[0] for block in z.split(128)])
    probs=[];paths=[]
    hook=net.classifier.register_forward_hook(lambda mod,args,result:probs.append(result))
    try:
        for i,h in enumerate(states,1):
            paths.append(transform_trajectory(net(h[None],k=20,all_modalities=modalities)))
            if not i%100:print('Decoded',i,flush=True)
    finally:hook.remove()
    assert len(probs)==len(past)
    ids=torch.cat([torch.argsort(q,descending=True)[:,:20] for q in probs])
    allp=torch.cat(probs)
    torch.testing.assert_close(allp.sum(1),torch.ones(len(allp),device='cpu'))
    return torch.stack(paths).cpu().numpy(),allp.gather(1,ids).cpu().numpy()
def run(fold):
    assert fold in ('eth','hotel','univ','zara1','zara2')
    start=time.time();print(fold,time.asctime(time.gmtime()),flush=True)
    obs=D/'private/observations.npy'
    path,scores=infer(np.load(obs,allow_pickle=False),W/'saved_models/ethucy'/fold)
    assert path.shape==(len(scores),20,12,2) and scores.shape==(len(scores),20)
    assert np.isfinite(path).all() and np.isfinite(scores).all()
    assert (scores[:,:-1]>=scores[:,1:]).all() and scores.min()>=0 and scores.sum(1).min()>0
    dest=D/'private'/f'{fold}.npz'
    np.savez(dest.with_suffix('.tmp.npz'),paths=path,scores=scores)
    dest.with_suffix('.tmp.npz').replace(dest)
    rec=dict(fold=fold,n=len(scores),observations=sha(obs),pred_sha256=sha(dest),
             torch=torch.__version__,numpy=np.__version__,device='cpu',elapsed_s=time.time()-start)
    (D/'logs'/f'{fold}.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(rec,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    run(sys.argv[1])
