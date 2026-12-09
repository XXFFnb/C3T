"""Small CPU checks of formulas, shared masks, zeros, ties and native arithmetic."""
import os
from .common import DEFAULT, METHODS, ROOT, require, setup, identities, input_paths, guard


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','hide CUDA for smoke test')
    out = DEFAULT/'smoke'
    setup(out)
    with guard(out,input_paths(identities()),[]) as audit:
        import numpy as np
        import torch
        from .metrics import rivals,coordinate,measure,summary
        from .native import forward
        from .evaluate import load_endpoint
        torch.set_num_threads(2)
        states = np.array([[1,1,0,1],[0,0,1,0]],np.int8)
        reliable = np.ones((2,4),bool)
        y, r = np.array([0]),np.array([[1]])
        t,mask = coordinate(states,reliable,y,r)
        w = np.array([[[1.,0],[0,1],[1,0],[0,0]],[[0,0],[0,0],[0,0],[0,0]]])
        delta = np.array([[[1.,0],[0,-2],[0,0],[1,0]]])
        values = measure(w,delta,y,r,t,mask)
        stats = summary(values)
        require(stats['valid_triples']==4 and stats['zero_delta_slots']==1 and stats['zero_v_slots']==1,'explicit zeros')
        require(stats['R_sign']==.25 and stats['R_align']==0 and stats['polarity_violation_rate']==.25,'sign/alignment')
        require(stats['polarity_nonagreement_rate']==.75 and stats['exact_zero_signed_q']==2,'ties remain denominator')
        scaled = measure(w,delta*7,y,r,t,mask)
        require(np.array_equal(values['alignment'],scaled['alignment'])
                and summary(scaled)['R_sign']==stats['R_sign'],'positive norm rescaling invariance')
        reliable[1,1]=False
        _, masked = coordinate(states,reliable,y,r)
        require(int(masked.sum())==3,'reliability mask independent of geometry')
        scores = np.array([[4.,4.,4.,4.]])
        require(np.array_equal(rivals(scores,np.array([1]),3),[[0,2,3]]),'stable fixed B rival tie policy')
        # Functional path vs independently assembled native modules on 2 synthetic cached rows.
        with torch.inference_mode():
            packed=load_endpoint(identities()['seed0_B'])
            s,a=packed['state_dict'],packed['adapter_state_dict']
            torch.manual_seed(721)
            pool,dino=torch.randn(2,512),torch.randn(2,768)
            p,logits,ep,en=forward(s,a,pool,dino)
            adapter=torch.nn.Sequential(torch.nn.LayerNorm(768,eps=1e-5),torch.nn.Linear(768,512))
            adapter.load_state_dict(a,strict=True)
            fc=torch.nn.Linear(512,1000)
            fc.load_state_dict({k:s['pre_concept_model.fc.'+k] for k in ('weight','bias')})
            contexts=[];probs=[]
            probability=torch.nn.Linear(64,1)
            probability.load_state_dict({k:s['concept_prob_generators.0.'+k] for k in ('weight','bias')})
            x=fc(pool+adapter(dino))
            for k in range(112):
                generator=torch.nn.Sequential(torch.nn.Linear(1000,64),torch.nn.LeakyReLU())
                generator.load_state_dict({n:s[f'concept_context_generators.{k}.'+n] for n in ('0.weight','0.bias')})
                c=generator(x);contexts.append(c[:,None]);probs.append(torch.sigmoid(probability(c)))
            contexts=torch.cat(contexts,1);probs=torch.cat(probs,-1)
            head=torch.nn.Linear(3584,200)
            head.load_state_dict({k:s['c2y_model.0.'+k] for k in ('weight','bias')})
            z=contexts[:,:,:32]*probs[:,:,None]+contexts[:,:,32:]*(1-probs[:,:,None])
            require(torch.equal(p,probs) and torch.equal(logits,head(z.flatten(1)))
                    and torch.equal(ep,contexts[:,:,:32]) and torch.equal(en,contexts[:,:,32:]),'native arithmetic parity')
            # Analytic sensitivity is the frozen-context derivative of a task margin w.r.t. concept probability.
            head_w=s['c2y_model.0.weight'].reshape(200,112,32).double()
            direction=head_w[5]-head_w[7]
            q=(direction*(ep.double()-en.double())).sum(-1)
            k=13;step=1e-4
            prob64=p.double(); prob_up=prob64.clone();prob_up[:,k]+=step
            def margin(pr):
                z64=ep.double()*pr[:,:,None]+en.double()*(1-pr[:,:,None])
                return (direction*z64).sum((1,2))
            require(torch.allclose((margin(prob_up)-margin(prob64))/step,q[:,k],atol=1e-9,rtol=1e-9),'margin derivative formula')
        require(not torch.cuda.is_initialized(),'no CUDA initialized')
        audit.clean()
        print('PASS: shared triples, strict signs, explicit zero denominators, tie policy, norm invariance, native replay, analytic q; CPU only')


if __name__=='__main__':
    main()
