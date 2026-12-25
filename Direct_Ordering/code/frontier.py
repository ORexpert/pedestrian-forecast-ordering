from search import *
# E is mean over 3 errors and 16 budgets. J is a union event.
def frontier(f,a,base,rounds=8,detail=False,fix=False):
    B=len(f);edits=edit(f.device,'tail' if fix else 'all')
    S=len(edits)
    weights=f.new_tensor([[1,0,0,0],[1,2,0,0],[1,0,2,0],[1,0,0,10.]])
    if not detail:weights=weights[:2]
    L=len(weights)
    b=torch.arange(B,device=f.device)
    v=loss_table(f,a,base)
    cost=(v[:,:,None]*weights).sum(-1)
    order=base[b[:,None],cost.argmin(1)]
    # Only use the off and joint search neighborhoods for the shared decision set.
    allval=[v]; allord=[base]
    for it in range(rounds):
        pool=order[:,:,edits].reshape(B,L*S,20)
        table=loss_table(f,a,pool).reshape(B,L,S,4)
        idx=(table*weights[:,None,:]).sum(-1).argmin(2)
        order=pool[b[:,None],idx+torch.arange(L,device=f.device)*S]
        allval.append(table[:,:2].flatten(1,2));allord.append(pool[:,:2*S])
    out={k:order[:,i]for i,k in enumerate(['off','jump','terminal','peak'][:L])}
    vals=torch.cat(allval,1)
    opts=torch.cat(allord,1)
    e,j,u,p=vals.unbind(-1)
    # Base 0 is always HYPER, included in the menu
    ce=e<=e[:,:1]
    best=e.amin(1,keepdim=True)
    def choose(c,mask=True):
        if mask is not True:c=c.masked_fill(~mask,torch.inf)
        return opts[b,c.argmin(1)]
    out['sharedOff']=choose(e)
    out['sharedJump']=choose(e+2*j)
    out['guard']=choose(e+2*j,ce)
    if detail:
        out['sharedTerminal']=choose(e+2*u)
        out['sharedPeak']=choose(e+10*p)
        out['light']=choose(e+.5*j)
        out['heavy']=choose(e+6*j)
        out['strict']=choose(e+6*j,ce)
        out['delta']=choose(e+2*j,e<=best+.01)
        out['zero']=choose(j,ce)
    return out
