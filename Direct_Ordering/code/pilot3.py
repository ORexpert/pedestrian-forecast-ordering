from pilot import *
from mixture import scenarios
from frontier import frontier
@torch.inference_mode()
def trial(d,f,N=1024):
    x,h,y,refs,hold=old(d,f)
    net=model(hold,17)
    output={}
    st=time.time()
    for j in range(0,len(x),384):
        sl=slice(j,j+384)
        X,H=[torch.as_tensor(t[sl],dtype=torch.float32,device='cuda')for t in (x,h)]
        base=torch.stack([torch.as_tensor(refs[k][sl],device='cuda',dtype=torch.int32)for k in ('HYPER_FPS','Score','MTR_NMS')],1)
        for style in ['quarter','learn']:
            F,A=costs(X,scenarios(net,X,H,N,style))
            z=frontier(F,A,base,detail=True)
            for k,o in z.items():output.setdefault(style+'_'+k,[]).append(o.cpu().numpy())
    od={k:np.concatenate(o)for k,o in output.items()}
    val=metrics(x,y,{**refs,**od})
    name=f'{d}_{f}_{N}'
    print(name,len(x),time.time()-st,flush=True)
    (D/'results'/f'front_{name}.json').write_text(json.dumps(val,indent=1))
if __name__=='__main__':
    for d in sys.argv[1:]:trial(*d.split(':'))
