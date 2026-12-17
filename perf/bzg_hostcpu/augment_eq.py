"""Bitwise check: augment_conformers against the per-uid center_random_augmentation loop it replaces.

Random conformer layouts (contiguous, permuted and missing uids, zero and masked atoms, conformers above the
batched size). Prints the number of trials that differ in any bit (must be 0) and both arms CPU seconds.
"""
import sys, time, torch
from tt_bio.data.featurizer import augment_conformers
from tt_bio.boltz2 import center_random_augmentation
def ref(ref_pos, resolved_mask, ref_space_uid, gen):
    for i in range(torch.max(ref_space_uid)):
        included = ref_space_uid == i
        if torch.sum(included) > 0 and torch.any(resolved_mask[included]):
            ref_pos[included] = center_random_augmentation(ref_pos[included][None], resolved_mask[included][None], centering=True, generator=gen)[0]
bad=0; tr=tn=0
for trial in range(300):
    g=torch.Generator().manual_seed(trial)
    nres = [1,5,40,512,800][trial%5]
    sizes = torch.randint(1, 30 if trial%3==0 else 15, (nres,), generator=g)
    uid = torch.repeat_interleave(torch.arange(nres), sizes)
    if trial%4==1: uid = uid[torch.randperm(len(uid), generator=g)]
    if trial%7==2: uid = torch.where(uid%9==3, uid+1, uid)   # missing uids
    pos = (torch.randn(len(uid),3, generator=g)*float(10**(trial%4)))
    if trial%6==0: pos[torch.rand(len(uid),generator=g)<0.1]=0.0
    if trial%10==5: pos=-pos.abs()
    mask = torch.rand(len(uid), generator=g) < (1.0 if trial%2 else 0.8)
    if trial%5==3: mask[uid%4==0]=False
    a,b = pos.clone(), pos.clone()
    t0=time.perf_counter(); ref(a, mask, uid, torch.Generator().manual_seed(trial+7)); tr+=time.perf_counter()-t0
    t0=time.perf_counter(); augment_conformers(b, mask, uid, torch.Generator().manual_seed(trial+7)); tn+=time.perf_counter()-t0
    if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
        bad+=1; d=(a!=b).any(1); print('trial',trial,'diff rows',int(d.sum()),'max',float((a-b).abs().max()))
print('bad',bad,'ref s',round(tr,3),'new s',round(tn,3), torch.__version__)
