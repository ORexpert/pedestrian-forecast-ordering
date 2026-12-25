from pilot import *
from mixture import scenarios
@torch.inference_mode()
def trial(d,f,N=512):
    x,h,y,refs,hold=old(d,f)
    net=model(hold,17)
    output={}
    st=time.time()
    for j in range(0,len(x),512):
        sl=slice(j,j+512)
        X,H=[torch.as_tensor(t[sl],dtype=torch.float32,device='cuda')for t in (x,h)]
        base=torch.stack([torch.as_tensor(refs[k][sl],device='cuda',dtype=torch.int32)for k in ('HYPER_FPS','Score','MTR_NMS')],1)
        for style in ['learn','quarter','half','wide','motion','native']:
            F,A=costs(X,scenarios(net,X,H,N,style))
            z=search(F,A,base,[('off',0,0,0),('low',.65,0,0),('mid',2,0,0),('high',6,0,0)],8)
            for k,o in z.items():output.setdefault(style+'_'+k,[]).append(o.cpu().numpy())
    od={k:np.concatenate(o)for k,o in output.items()}
    val=metrics(x,y,{**refs,**od})
    name=f'{d}_{f}_{N}'
    print(name,len(x),time.time()-st,flush=True)
    (D/'results'/f'mix_{name}.json').write_text(json.dumps(val,indent=1))
if __name__=='__main__':
    for d in sys.argv[1:]:trial(*d.split(':'))
