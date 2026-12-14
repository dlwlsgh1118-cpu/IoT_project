"""Check an SAE-equivalent latent rotation on source CSV rows and frozen weights."""
from pathlib import Path
import argparse
import copy
import json
import numpy as np
import torch
from run_real_campaign import StudySAE
from run_rotation_control import orthogonal

HERE=Path(__file__).resolve().parent
def main(root):
    torch.set_num_threads(1);folder=root/"campaign_v1/job_00"
    checkpoint=torch.load(folder/"resume.pt",map_location="cpu",weights_only=False)
    model=StudySAE("norm",10.);model.load_state_dict(checkpoint["state"]);model.eval()
    rotated=copy.deepcopy(model);q=torch.tensor(orthogonal(0),dtype=torch.float32)
    with torch.no_grad():
        rotated.encoder.encoder_network[2].weight.copy_(q.T@model.encoder.encoder_network[2].weight)
        rotated.encoder.encoder_network[2].bias.copy_(q.T@model.encoder.encoder_network[2].bias)
        rotated.decoder.decoder_network[0].weight.copy_(model.decoder.decoder_network[0].weight@q)
    ids=json.loads((folder/"split_ids.json").read_text(encoding="utf-8"))["1"]["train"][:64]
    raw=np.loadtxt(root/"data/noniid-10-Client_Data/Client-1/normal/data.csv",delimiter=",")
    with np.load(folder/"latents/client_01.npz",allow_pickle=False) as a:
        x=torch.tensor((raw[ids]-a["input_mean"])/a["input_scale"],dtype=torch.float32)
    with torch.no_grad():h,y,loss=model(x);hr,yr,lr=rotated(x)
    errors=dict(max_reconstruction_error=float((y-yr).abs().max()),
                max_latent_rotation_error=float((h@q-hr).abs().max()),
                max_norm_error=float((h.norm(dim=1)-hr.norm(dim=1)).abs().max()),
                shrink_loss_error=float(abs(loss-lr)),rows=len(x))
    assert torch.allclose(y,yr,atol=1e-5,rtol=1e-5)
    assert torch.allclose(h@q,hr,atol=1e-5,rtol=1e-5)
    assert abs(float(loss-lr))<1e-5
    (HERE/"results/rotation_reconstruction_check.json").write_text(json.dumps(errors,indent=2),encoding="utf-8")
    print(json.dumps(errors,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);main(p.parse_args().root)
