"""
SSAT worker script — run as a subprocess from inside BCH/SSAT/.
Called automatically by pipeline_v10.py. Do NOT run directly.
"""
import os, sys

_makeup_path   = sys.argv[1]
_nomakeup_path = sys.argv[2]
_output_path   = sys.argv[3]
_weights_path  = sys.argv[4]

sys.argv = sys.argv[:1]

sys.path.insert(0, os.getcwd())   # os.getcwd() == SSAT/

import cv2
import numpy as np
import torch

from options import MakeupOptions

import networks as ssat_networks
import model as ssat_model


def build_parse_tensor(bgr_256):
    ycrcb = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2YCrCb)
    mask  = (
        (ycrcb[:,:,1] >= 133) & (ycrcb[:,:,1] <= 173) &
        (ycrcb[:,:,2] >= 77)  & (ycrcb[:,:,2] <= 127) &
        (ycrcb[:,:,0] >= 40)
    ).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    return t.repeat(1, 18, 1, 1)


def bgr_to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    t   = torch.from_numpy(rgb / 255.0 * 2.0 - 1.0)
    return t.permute(2,0,1).unsqueeze(0)


def tensor_to_bgr(t):
    arr = t.squeeze(0).permute(1,2,0).detach().cpu().numpy()
    arr = np.clip((arr + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def main():
    makeup_bgr   = cv2.imread(_makeup_path)
    nomakeup_bgr = cv2.imread(_nomakeup_path)
    assert makeup_bgr   is not None, f"Cannot read: {_makeup_path}"
    assert nomakeup_bgr is not None, f"Cannot read: {_nomakeup_path}"

    parser = MakeupOptions()
    opts   = parser.parse()
    opts.phase          = "test_pair"
    opts.dataroot       = "./examples/images"
    opts.result_dir     = "./inference_results/"
    opts.checkpoint_dir = "./weights"
    opts.gpu            = -1

    def _init_net_cpu(net, gpu, init_type="normal", gain=0.02):
        net.to(torch.device("cpu"))
        ssat_networks.init_weights(net, init_type, gain)
        return net

    ssat_networks.init_net = _init_net_cpu
    ssat_model.init_net = _init_net_cpu

    model = ssat_model.MakeupGAN(opts)

    ckpt = torch.load(_weights_path, map_location="cpu")
    model.enc_content.load_state_dict(ckpt["enc_c"])
    model.enc_makeup.load_state_dict(ckpt["enc_a"])
    model.enc_semantic.load_state_dict(ckpt["enc_s"])
    model.transformer.load_state_dict(ckpt["enc_trans"])
    model.gen.load_state_dict(ckpt["gen"])
    model.eval()
    print(f"  [Worker] SSAT weights loaded  epoch={ckpt['ep']}")

    device = model.gpu
    with torch.no_grad():
        model.non_makeup       = bgr_to_tensor(makeup_bgr).to(device)
        model.makeup           = bgr_to_tensor(nomakeup_bgr).to(device)
        model.non_makeup_parse = build_parse_tensor(makeup_bgr).to(device)
        model.makeup_parse     = build_parse_tensor(nomakeup_bgr).to(device)
        model.transfer         = bgr_to_tensor(nomakeup_bgr).to(device)
        model.removal          = bgr_to_tensor(makeup_bgr).to(device)
        model.forward()
        removed = model.z_removal

    result = tensor_to_bgr(removed)
    cv2.imwrite(_output_path, result)
    print(f"  [Worker] Result saved -> {_output_path}")


if __name__ == "__main__":
    main()
