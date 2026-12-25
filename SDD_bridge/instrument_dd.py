"""Add an output hook to a private working copy of DD-MDN. The input stays unchanged."""
from pathlib import Path
import hashlib, argparse

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--confidence',action='store_true')
    opts=p.parse_args()
    buf=opts.source.read_bytes()
    if hashlib.sha256(buf).hexdigest()!='cbff29f3c3da7b7e8f608d8b4bab70e6124379f5f624d7f54012701093f505f1':
        raise ValueError('Expected pinned DD-MDN framework/misc/forecast.py')
    txt=buf.decode()
    anchor='                # Aggregate and format'
    if txt.count(anchor)!=1:
        raise ValueError('Cannot identify aggregation point')
    name='confidence.npz' if opts.confidence else 'capture_rows.npz'
    add='                        probs=torch.cat(self.hypos_prob).numpy(),\n' if opts.confidence else ''
    hook=f'''                # Local IVC replay archive, after native displacement calculation.
                with open("{name}", "xb") as ivc_file:
                    np.savez_compressed(ivc_file,
                        source=np.asarray([obj["source"] for batch in self.scene_info for obj in batch]),
                        paths=torch.cat(self.hypos).numpy(),
{add}                        truth=torch.cat(self.agent_future_traj).numpy(),
                        rotation=np.asarray([obj["rotation"] for batch in self.scene_info for obj in batch]),
                        native_px=np.stack((np.stack(min_ade_px),np.stack(min_fde_px)),axis=1))
'''
    src=txt.replace(anchor,hook+anchor)
    compile(src,str(opts.output),'exec')
    with opts.output.open('x') as f:
        f.write(src)

if __name__=='__main__':
    main()
