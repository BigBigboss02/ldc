"""CPU sanity checks for sidecar transport, timing, isolation and result aggregation."""
import copy
import json
from pathlib import Path
import tempfile
import torch
from torch import nn
from ldc_v3 import LDC, Settings
from ldc_v3_module import V3Sidecar, fuse, oracle_cosine
from run_baselines_ldc_v3 import summarize

class Encoder(nn.Module):
    def __init__(self, head=False):
        super().__init__()
        self.conv=nn.Conv2d(3,8,3,padding=1)
        self.bn=nn.BatchNorm2d(8)
        self.fc=nn.Linear(8,10) if head else nn.Identity()
    def forward(self,x):
        return self.fc(self.bn(self.conv(x)).relu().mean((2,3)))


def check():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    net=Encoder(); proto=torch.randn(10,8)
    v3=LDC(copy.deepcopy(net),proto,Settings())
    side=V3Sidecar(copy.deepcopy(net),proto)
    for t in range(15):
        x=torch.randn(16,3,8,8)+t*.1
        # Copy exact pre-gradient V3 encoder into the sidecar; both should compute
        # the same features, transported prototypes and logits as original V3.
        before={k:v.clone() for k,v in v3.net.state_dict().items()}
        rng=torch.random.get_rng_state().clone()
        logits,z,metrics=side.step(x,v3.net)
        assert torch.equal(rng,torch.random.get_rng_state())
        assert all(torch.equal(v,v3.net.state_dict()[k]) for k,v in before.items())
        actual,actual_z,_=v3.step(x)
        assert torch.allclose(logits,actual,atol=1e-6,rtol=1e-5)
        assert torch.allclose(z,actual_z,atol=1e-6,rtol=1e-5)
        assert torch.allclose(side.prototypes,v3.prototypes,atol=1e-6,rtol=1e-5)
        assert metrics['prototype_max_relative_move']<=.010001
        pred=torch.randn_like(logits)
        assert torch.equal(fuse(pred,logits,0).argmax(1),pred.argmax(1))
        assert torch.equal(fuse(pred,logits,1).argmax(1),logits.argmax(1))
        assert torch.allclose(fuse(pred,logits).sum(1),torch.ones(len(x)))
        before=side.prototypes.clone()
        oracle_cosine(side.prototypes,z,torch.arange(len(x))%10)
        assert torch.equal(before,side.prototypes)
    # Native model with a classifier and target-batch BN (running stats absent).
    native=Encoder(head=True)
    native.bn.running_mean=None; native.bn.running_var=None; native.bn.track_running_stats=False
    side.step(torch.randn(16,3,8,8),native)
    assert native.bn.running_mean is None and native.bn.running_var is None
    # Validate aggregation without requiring the upstream repository.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for s in (101,102,103):
            d=root/'jobs'/'roid'/f'seed_{s}';d.mkdir(parents=True)
            (d/'run.json').write_text(json.dumps(dict(identity={},native_accuracy=.77,combined_accuracy=.78,improvement_pp=1.,module_accuracy=.75,native_last_segment_accuracy=.8,combined_last_segment_accuracy=.81,old_baseline_status='per_segment_counts_match')))
        summarize(root,['roid'],[101,102,103])
        assert '0.78' in (root/'summary.csv').read_text()
    print('PASS: exact standalone V3 sidecar feature/transport equivalence on synthetic stream; native state and RNG isolation; fusion endpoints; oracle isolation; aggregation.')

if __name__=='__main__': check()
