"""
V10 Full-Dataset Identity Verification Pipeline
================================================

Covers all 13 video sources:
  V1  Android .mp4                       (Victor beard)
  V2  Android no beard version 2.mp4     (Victor no-beard)
  V3  IOS.mov                            (Victor beard, iOS)
  V4  IOS M-No Beard .mov                (Victor no-beard, iOS)
  V5  Android video 5.mp4                (Victor extra)
  V6  IOS -Sha V6 .MOV                   (Sha)
  V7  IOS - Rusl V7.mov                  (Rusl)
  V8  V8 instagram Make up / No make up
  V9  V9 Instagram Make up / No make up
  V10 V10 Instagram Make up / No make up
  V11 V11 instagram Make up / No make up
  V12 V12 instagram Make up / No make up
  V13 V13 instagram Make up / No make up

Pipeline per frame:
  MTCNN (detection + landmarks) -> Alignment 256x256
    -> SSAT via subprocess (makeup removal / normalisation)
    -> Resize 112x112
    -> AdaFace IR-18 ONNX -> 512-d embedding
    -> L2 normalisation -> unit vector
    -> Cosine similarity analysis across ALL requested pairs

WHY SUBPROCESS FOR SSAT:
  SSAT has a genuine circular import between its own files:
      SSAT/model.py    -> import networks
      SSAT/networks.py -> from model import MakeupGAN   (circular!)
  Solution: run SSAT in its own dedicated Python process (ssat_worker.py)
  that starts from inside SSAT/, where the circular import does not exist.

Directory layout expected:
  BCH/
  +-  pipeline_v10.py          <-- THIS FILE  (run from BCH/)
  +-  ssat_worker.py           <-- worker script  (auto-generated on first run)
  +-  Video_Dataset/
  |   +-  Android .mp4
  |   +-  Android no beard version 2.mp4
  |   +-  IOS.mov
  |   +-  IOS M-No Beard .mov
  |   +-  Android video 5.mp4
  |   +-  IOS -Sha V6 .MOV
  |   +-  IOS - Rusl V7.mov
  |   +-  V8 instagram Make up.mp4
  |   +-  V8 instagram No make up.mp4
  |   +-  V9 Instagram Make up.mp4
  |   +-  V9 Instagram No make up.mp4
  |   +-  V10 Instagram Make up.mp4
  |   +-  V10 Instagram No make up.mp4
  |   +-  V11 instagram Make up.mp4
  |   +-  V11 instagram No make up.mp4
  |   +-  V12 instagram Make up.mp4
  |   +-  V12 instagram No make up.mp4
  |   +-  V13 instagram Make up.mp4
  |   +-  V13 instagram No make up.mp4
  +-  SSAT/
  |   +-  model.py
  |   +-  networks.py
  |   +-  options.py
  |   +-  saver.py
  |   +-  dataset_makeup.py
  |   +-  weights/
  |       +-  00999.pth
  +-  adaface-onnx/
      +-  weights/
          +-  adaface_ir_18.onnx

Run from BCH/:
    python3 pipeline_v10.py
"""

import os
import sys
import cv2
import json
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort
from skimage import transform as skimage_transform
from facenet_pytorch import MTCNN
from itertools import combinations

# =============================================================================
#  PATHS
# =============================================================================

_BCH_DIR  = os.path.abspath(os.path.dirname(__file__))
_SSAT_DIR = os.path.join(_BCH_DIR, "SSAT")

SSAT_WEIGHTS  = os.path.join(_SSAT_DIR, "weights", "00999.pth")
ADAFACE_ONNX  = "/home/victor/Documents/Desktop/Adaface/adaface-onnx/weights/adaface_ir_18.onnx"

OUTPUT_DIR    = "output_pipeline_v10"
WORKER_SCRIPT = os.path.join(_BCH_DIR, "ssat_worker.py")

# =============================================================================
#  VIDEO CATALOGUE
#
#  Single videos (V1–V7) are treated as standalone sources.
#  Paired videos (V8–V13) each have a makeup + no-makeup clip.
#
#  Each entry in VIDEO_CATALOGUE:
#    key   : short identifier used in report labels and output directories
#    type  : "single" | "makeup" | "nomakeup"
#    path  : path relative to BCH/
#    pair  : for makeup/nomakeup entries, the key of their partner (optional,
#            used when routing SSAT reference frames)
# =============================================================================

VIDEO_CATALOGUE = {
    # ── V1-V5: single-clip identities ─────────────────────────────────────
    "V1": {
        "type": "single",
        "path": "Video_Dataset/Android .mp4",
        "label": "V1 (Android beard)",
    },
    "V2": {
        "type": "single",
        "path": "Video_Dataset/Android no beard version 2.mp4",
        "label": "V2 (Android no-beard)",
    },
    "V3": {
        "type": "single",
        "path": "Video_Dataset/IOS.mov",
        "label": "V3 (iOS beard)",
    },
    "V4": {
        "type": "single",
        "path": "Video_Dataset/IOS M-No Beard .mov",
        "label": "V4 (iOS no-beard)",
    },
    "V5": {
        "type": "single",
        "path": "Video_Dataset/Android video 5.mp4",
        "label": "V5 (Android extra)",
    },
    # ── V6-V7: single-clip different identities ───────────────────────────
    "V6": {
        "type": "single",
        "path": "Video_Dataset/IOS -Sha V6 .MOV",
        "label": "V6 (Sha)",
    },
    "V7": {
        "type": "single",
        "path": "Video_Dataset/IOS - Rusl V7.mov",
        "label": "V7 (Rusl)",
    },
    # ── V8: Instagram makeup pair ─────────────────────────────────────────
    "V8_Makeup": {
        "type": "makeup",
        "path": "Video_Dataset/V8 instagram Make up.mp4",
        "label": "V8 (Instagram makeup)",
        "nomakeup_partner": "V8_No_Makeup",
    },
    "V8_No_Makeup": {
        "type": "nomakeup",
        "path": "Video_Dataset/V8 instagram No make up.mp4",
        "label": "V8 (Instagram no-makeup)",
    },
    # ── V9 ────────────────────────────────────────────────────────────────
    "V9_Makeup": {
        "type": "makeup",
        "path": "Video_Dataset/V9 Instagram Make up.mp4",
        "label": "V9 (Instagram makeup)",
        "nomakeup_partner": "V9_No_Makeup",
    },
    "V9_No_Makeup": {
        "type": "nomakeup",
        "path": "Video_Dataset/V9 Instagram No make up.mp4",
        "label": "V9 (Instagram no-makeup)",
    },
    # ── V10 ───────────────────────────────────────────────────────────────
    "V10_Makeup": {
        "type": "makeup",
        "path": "Video_Dataset/V10 Instagram Make up.mp4",
        "label": "V10 (Instagram makeup)",
        "nomakeup_partner": "V10_No_Makeup",
    },
    "V10_No_Makeup": {
        "type": "nomakeup",
        "path": "Video_Dataset/V10 Instagram No make up.mp4",
        "label": "V10 (Instagram no-makeup)",
    },
    # ── V11 ───────────────────────────────────────────────────────────────
    "V11_Makeup": {
        "type": "makeup",
        "path": "Video_Dataset/V11 instagram Make up.mp4",
        "label": "V11 (Instagram makeup)",
        "nomakeup_partner": "V11_No_Makeup",
    },
    "V11_No_Makeup": {
        "type": "nomakeup",
        "path": "Video_Dataset/V11 instagram No make up.mp4",
        "label": "V11 (Instagram no-makeup)",
    },
    # ── V12 ───────────────────────────────────────────────────────────────
    "V12_Makeup": {
        "type": "makeup",
        "path": "Video_Dataset/V12 instagram Make up.mp4",
        "label": "V12 (Instagram makeup)",
        "nomakeup_partner": "V12_No_Makeup",
    },
    "V12_No_Makeup": {
        "type": "nomakeup",
        "path": "Video_Dataset/V12 instagram No make up.mp4",
        "label": "V12 (Instagram no-makeup)",
    },
    # ── V13 ───────────────────────────────────────────────────────────────
    "V13_Makeup": {
        "type": "makeup",
        "path": "Video_Dataset/V13 instagram Make up.mp4",
        "label": "V13 (Instagram makeup)",
        "nomakeup_partner": "V13_No_Makeup",
    },
    "V13_No_Makeup": {
        "type": "nomakeup",
        "path": "Video_Dataset/V13 instagram No make up.mp4",
        "label": "V13 (Instagram no-makeup)",
    },
}

# Ordered list of all 19 keys (13 distinct video files + 6 no-makeup partners)
ALL_KEYS = [
    "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8_Makeup",    "V8_No_Makeup",
    "V9_Makeup",    "V9_No_Makeup",
    "V10_Makeup",   "V10_No_Makeup",
    "V11_Makeup",   "V11_No_Makeup",
    "V12_Makeup",   "V12_No_Makeup",
    "V13_Makeup",   "V13_No_Makeup",
]

# Instagram pair groups (for intra-pair + cross-pair comparisons)
INSTAGRAM_PAIRS = ["V8", "V9", "V10", "V11", "V12", "V13"]

# =============================================================================
#  CONFIG
# =============================================================================

FRAME_SKIP       = 2
FRAMES_PER_VIDEO = 20
CANDIDATE_POOL   = 150
BATCH_SIZE       = 8

SSAT_SIZE    = 256
ADAFACE_SIZE = 112

MTCNN_MIN_FACE   = 15
MTCNN_THRESHOLDS = [0.5, 0.6, 0.7]

COSINE_THRESHOLD = 0.75

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
#  CANONICAL LANDMARKS
# =============================================================================

_DST_256 = np.array([
    [38.2946 * 256 / 112,  51.6963 * 256 / 112],
    [73.5318 * 256 / 112,  51.5014 * 256 / 112],
    [56.0252 * 256 / 112,  71.7366 * 256 / 112],
    [41.5493 * 256 / 112,  92.3655 * 256 / 112],
    [70.7299 * 256 / 112,  92.2041 * 256 / 112],
], dtype=np.float64)

_DST_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)

# =============================================================================
#  DRAWING CONSTANTS
# =============================================================================

BOX_COLOUR      = (255,   0,   0)
TEXT_COLOUR     = (255, 255, 255)
LANDMARK_COLOUR = {0:(0,255,0), 1:(0,255,0), 2:(0,0,255), 3:(255,165,0), 4:(255,165,0)}
LANDMARK_NAMES  = ["L-Eye", "R-Eye", "Nose", "M-L", "M-R"]
LANDMARK_RADIUS = 5


# =============================================================================
#  SECTION 1 — SSAT WORKER SCRIPT
# =============================================================================

WORKER_CODE = '''\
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
    print(f"  [Worker] SSAT weights loaded  epoch={ckpt[\'ep\']}")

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
'''


def write_worker_script():
    with open(WORKER_SCRIPT, "w") as f:
        f.write(WORKER_CODE)
    print(f"  [Worker] Script written -> {WORKER_SCRIPT}")


# =============================================================================
#  SECTION 2 — CALL SSAT VIA SUBPROCESS
# =============================================================================

def run_ssat_subprocess(makeup_path: str,
                         nomakeup_path: str,
                         output_path: str) -> bool:
    cmd = [
        sys.executable,
        WORKER_SCRIPT,
        makeup_path,
        nomakeup_path,
        output_path,
        SSAT_WEIGHTS,
    ]
    result = subprocess.run(
        cmd,
        cwd=_SSAT_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"  [SSAT Worker] FAILED  returncode={result.returncode}")
        for line in (result.stdout or "").strip().splitlines()[-40:]:
            print("   ", line)
        for line in (result.stderr or "").strip().splitlines()[-40:]:
            print("   ", line)
        return False
    if not os.path.exists(output_path):
        print(f"  [SSAT Worker] Output file missing: {output_path}")
        return False
    return True


# =============================================================================
#  SECTION 3 — VIDEO UTILITIES
# =============================================================================

def get_video_rotation(video_path: str) -> int:
    try:
        cmd    = ["ffprobe", "-v", "quiet", "-print_format", "json",
                  "-show_streams", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data   = json.loads(result.stdout)
        for stream in data.get("streams", []):
            tags   = stream.get("tags", {})
            rotate = tags.get("rotate", tags.get("Rotate", None))
            if rotate is not None:
                return int(rotate)
            for sd in stream.get("side_data_list", []):
                if sd.get("side_data_type") == "Display Matrix":
                    r = sd.get("rotation", 0)
                    return int(r) if r else 0
    except Exception:
        pass
    return 0


def rotate_frame_upright(frame: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotation in (270, -90):
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotation in (180, -180):
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def laplacian_sharpness(crop: np.ndarray) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# =============================================================================
#  SECTION 4 — DRAWING
# =============================================================================

def draw_detections(frame, boxes, probs, landmarks, show_labels=False):
    canvas = frame.copy()
    if boxes is None:
        return canvas
    h_img, w_img = canvas.shape[:2]
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        conf   = float(probs[i]) if probs is not None else 0.0
        lmarks = landmarks[i]    if landmarks is not None else None
        x1, y1 = max(x1, 0),         max(y1, 0)
        x2, y2 = min(x2, w_img - 1), min(y2, h_img - 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOUR, 2)
        cv2.putText(canvas, f"{conf:.2f}", (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOUR, 1, cv2.LINE_AA)
        if lmarks is not None:
            for j, (lx, ly) in enumerate(lmarks):
                lx, ly = int(lx), int(ly)
                colour = LANDMARK_COLOUR.get(j, (0, 255, 255))
                cv2.circle(canvas, (lx, ly), LANDMARK_RADIUS, colour, -1)
                cv2.circle(canvas, (lx, ly), LANDMARK_RADIUS + 1, (0, 0, 0), 1)
                if show_labels:
                    name = LANDMARK_NAMES[j] if j < len(LANDMARK_NAMES) else str(j)
                    cv2.putText(canvas, name, (lx + 7, ly + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# =============================================================================
#  SECTION 5 — MTCNN: PICK SHARPEST FRAMES
# =============================================================================

def pick_sharp_frames(video_path: str, detector: MTCNN) -> list:
    rotation = get_video_rotation(video_path)
    cap      = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open: {video_path}")

    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, CANDIDATE_POOL, dtype=int).tolist()

    bgr_buf, rgb_buf, idx_buf = [], [], []
    candidates = []

    def detect_and_score():
        if not rgb_buf:
            return
        boxes_list, probs_list, lm_list = detector.detect(rgb_buf, landmarks=True)
        for fi, bgr, boxes, probs, lmarks in zip(
                idx_buf, bgr_buf, boxes_list, probs_list, lm_list):
            if boxes is None or len(boxes) == 0:
                continue
            areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
            best  = int(np.argmax(areas))
            x1, y1, x2, y2 = [int(v) for v in boxes[best]]
            h, w = bgr.shape[:2]
            x1, y1 = max(x1, 0),     max(y1, 0)
            x2, y2 = min(x2, w - 1), min(y2, h - 1)
            crop   = bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            candidates.append({
                "frame_idx": fi,
                "bgr_frame": bgr,
                "boxes":     boxes,
                "probs":     probs,
                "landmarks": lmarks,
                "sharpness": laplacian_sharpness(crop),
            })
        bgr_buf.clear(); rgb_buf.clear(); idx_buf.clear()

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        upright = rotate_frame_upright(frame, rotation)
        bgr_buf.append(upright)
        rgb_buf.append(cv2.cvtColor(upright, cv2.COLOR_BGR2RGB))
        idx_buf.append(idx)
        if len(bgr_buf) >= BATCH_SIZE:
            detect_and_score()

    detect_and_score()
    cap.release()

    if not candidates:
        print(f"  [WARN] No faces found in {CANDIDATE_POOL} sampled frames.")
        return []

    candidates.sort(key=lambda x: x["sharpness"], reverse=True)
    selected = candidates[:FRAMES_PER_VIDEO]
    selected.sort(key=lambda x: x["frame_idx"])

    vals = [s["sharpness"] for s in selected]
    print(f"  [MTCNN] Pool={len(candidates)} | Selected={len(selected)} | "
          f"sharpness min={min(vals):.1f} max={max(vals):.1f} mean={np.mean(vals):.1f}")
    return selected


# =============================================================================
#  SECTION 6 — FACE ALIGNMENT
# =============================================================================

def align_face_256(bgr_frame, landmarks, best_idx):
    src   = landmarks[best_idx].astype(np.float64)
    tform = skimage_transform.SimilarityTransform()
    if not tform.estimate(src, _DST_256):
        return None
    M = tform.params[:2]
    return cv2.warpAffine(bgr_frame, M, (SSAT_SIZE, SSAT_SIZE),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def align_face_112(bgr_frame, landmarks, best_idx):
    src   = landmarks[best_idx].astype(np.float64)
    tform = skimage_transform.SimilarityTransform()
    if not tform.estimate(src, _DST_112):
        return None
    M = tform.params[:2]
    return cv2.warpAffine(bgr_frame, M, (ADAFACE_SIZE, ADAFACE_SIZE),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


# =============================================================================
#  SECTION 7 — ADAFACE IR-18 ONNX
# =============================================================================

class AdaFaceONNX:
    def __init__(self, onnx_path: str):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"AdaFace ONNX not found: {onnx_path}")
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if torch.cuda.is_available()
            else ["CPUExecutionProvider"]
        )
        self.session    = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        print(f"  [AdaFace] Loaded  ({self.session.get_providers()[0]})")
        print(f"  [AdaFace] Input : {inp.name} shape={inp.shape}")
        print(f"  [AdaFace] Output: {out.name} shape={out.shape}")

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        x = bgr.astype(np.float32)
        x = (x / 255.0 - 0.5) / 0.5
        return x.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

    def __call__(self, bgr_112: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: self.preprocess(bgr_112)})
        return out[0].squeeze().astype(np.float32)


# =============================================================================
#  SECTION 8 — EMBEDDING FUSION + SIMILARITY
# =============================================================================

def fuse_embeddings(raw_embeddings: list) -> np.ndarray:
    stacked  = torch.tensor(np.stack(raw_embeddings))
    normed   = F.normalize(stacked, p=2, dim=1)
    averaged = normed.mean(dim=0)
    master   = F.normalize(averaged.unsqueeze(0), p=2, dim=1)
    return master.squeeze(0).numpy()


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.dot(v1, v2))


def self_consistency(embeddings: list) -> float:
    stacked = torch.tensor(np.stack(embeddings))
    normed  = F.normalize(stacked, p=2, dim=1)
    n = normed.shape[0]
    if n < 2:
        return 1.0
    sim   = torch.mm(normed, normed.T)
    upper = sim.triu(diagonal=1)
    return float(upper.sum() / (n * (n - 1) / 2))


# =============================================================================
#  SECTION 9 — GENERIC VIDEO PROCESSOR
#
#  All 19 video clips (single + makeup + nomakeup) go through the same core
#  logic.  The only difference is:
#    - nomakeup / single clips: we also save the first good 256x256 crop as
#      an SSAT reference frame (returned as ref_256_path).
#    - makeup clips: caller must supply ref_nomakeup_256_path.
#    - single clips (V1–V7): no SSAT reference is needed; we skip SSAT and
#      embed the raw aligned 112x112 crop directly (SSAT was trained for
#      cosmetic makeup, not facial hair differences).
# =============================================================================

def process_video(video_path: str,
                  key: str,
                  entry: dict,
                  detector: MTCNN,
                  adaface_model: AdaFaceONNX,
                  out_dir: str,
                  ref_nomakeup_256_path: str = None,
                  use_ssat: bool = True):
    """
    Process one video clip.

    Returns
    -------
    master_vec      : np.ndarray  512-d L2-normalised embedding
    ref_256_path    : str | None  path to first good 256x256 crop
                                  (non-None only for nomakeup/single clips)
    """
    vtype = entry["type"]
    label = entry["label"]

    print(f"\n{'='*60}")
    print(f"  KEY   : {key}")
    print(f"  LABEL : {label}")
    print(f"  TYPE  : {vtype}")
    print(f"  PATH  : {video_path}")
    print(f"{'='*60}")

    crops_dir = os.path.join(out_dir, key, "aligned_crops_256x256")
    ssat_dir  = os.path.join(out_dir, key, "ssat_processed_256x256")
    adaf_dir  = os.path.join(out_dir, key, "adaface_crops_112x112")
    ref_dir   = os.path.join(out_dir, key, "ssat_reference_256x256")
    for d in [crops_dir, ssat_dir, adaf_dir, ref_dir]:
        os.makedirs(d, exist_ok=True)

    selected = pick_sharp_frames(video_path, detector)
    if not selected:
        raise RuntimeError(f"No usable frames in {video_path}")

    raw_embeddings = []
    ref_256_path   = None   # will be populated for nomakeup/single clips

    for rank, item in enumerate(selected, start=1):
        fi        = item["frame_idx"]
        boxes     = item["boxes"]
        landmarks = item["landmarks"]
        bgr_frame = item["bgr_frame"]

        areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
        best  = int(np.argmax(areas))

        # ── Align to 256×256 ──────────────────────────────────────────────
        aligned_256 = align_face_256(bgr_frame, landmarks, best)
        if aligned_256 is None:
            print(f"  [SKIP] Alignment failed frame {fi}")
            continue

        aligned_path = os.path.abspath(
            os.path.join(crops_dir, f"rank{rank:02d}_frame{fi:06d}.png"))
        cv2.imwrite(aligned_path, aligned_256)

        # ── Save first good 256×256 as SSAT reference (nomakeup/single) ──
        if ref_256_path is None and vtype in ("nomakeup", "single"):
            ref_256_path = os.path.join(
                ref_dir, f"ref_frame{fi:06d}_256.png")
            cv2.imwrite(ref_256_path, aligned_256)
            print(f"  [Ref] Saved 256x256 SSAT reference from frame {fi}")

        # ── SSAT ──────────────────────────────────────────────────────────
        if use_ssat and vtype in ("makeup", "nomakeup"):
            # For makeup clips we need the no-makeup partner reference.
            # For nomakeup clips we use the clip's own reference.
            if vtype == "makeup":
                ref_path = ref_nomakeup_256_path
            else:
                ref_path = ref_256_path   # may still be None on frame 1

            if ref_path is None:
                print(f"  [WARN] No SSAT reference yet; using raw crop frame {fi}")
                processed_256 = aligned_256
            else:
                ssat_path = os.path.abspath(
                    os.path.join(ssat_dir,
                                 f"rank{rank:02d}_frame{fi:06d}_ssat.png"))
                print(f"  [SSAT] {vtype} rank={rank:02d} frame={fi} ...",
                      flush=True)
                success = run_ssat_subprocess(
                    makeup_path   = aligned_path,
                    nomakeup_path = os.path.abspath(ref_path),
                    output_path   = ssat_path,
                )
                processed_256 = cv2.imread(ssat_path) if success else aligned_256
                if not success:
                    print(f"  [SSAT] Fallback: raw aligned crop for frame {fi}")
        else:
            # Single clips (V1–V7) or SSAT disabled: embed raw aligned crop
            processed_256 = aligned_256

        # ── Resize 256×256 -> 112×112 ─────────────────────────────────────
        crop_112 = cv2.resize(processed_256, (ADAFACE_SIZE, ADAFACE_SIZE),
                              interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(
            os.path.join(adaf_dir,
                         f"rank{rank:02d}_frame{fi:06d}_112.png"),
            crop_112)

        # ── AdaFace embedding ─────────────────────────────────────────────
        raw_embeddings.append(adaface_model(crop_112))

    if not raw_embeddings:
        raise RuntimeError(f"No embeddings produced for {video_path}")

    master      = fuse_embeddings(raw_embeddings)
    consistency = self_consistency(raw_embeddings)
    norm        = float(np.linalg.norm(master))

    print(f"\n  [AdaFace] Embedded     : {len(raw_embeddings)}/{len(selected)}")
    print(f"  [AdaFace] L2 norm      : {norm:.6f}  "
          f"({'OK' if abs(norm - 1.0) < 1e-4 else 'WARNING'})")
    print(f"  [AdaFace] Consistency  : {consistency:.4f}")

    np.save(os.path.join(out_dir, key, "master_vector.npy"), master)
    return master, ref_256_path


# =============================================================================
#  SECTION 10 — BUILD ALL COMPARISON PAIRS
#
#  Requested comparisons:
#
#  A) For each Instagram pair Vx (x in 8..13):
#       Vx makeup  vs  Vx no-makeup          (same-person, makeup-difference)
#
#  B) For every combination of two Instagram pairs Vx, Vy (x != y):
#       Vx makeup     vs  Vy makeup
#       Vx no-makeup  vs  Vy no-makeup
#       Vx makeup     vs  Vy no-makeup
#       Vy makeup     vs  Vx no-makeup
#
#  C) Single-clip comparisons (V1–V7):
#       All C(7,2) = 21 pairs
#
#  D) Cross-group: every single clip vs every Instagram clip (makeup + nomakeup)
# =============================================================================

def build_comparison_pairs(embeddings: dict) -> list:
    """
    Returns list of (title, key_a, label_a, key_b, label_b) tuples.
    """
    pairs = []

    # ── A: intra-pair same-person ─────────────────────────────────────────
    for v in INSTAGRAM_PAIRS:
        mk_key = f"{v}_Makeup"
        no_key = f"{v}_No_Makeup"
        if mk_key in embeddings and no_key in embeddings:
            pairs.append((
                f"{v} makeup vs {v} no-makeup  [SAME PERSON]",
                mk_key, embeddings[mk_key]["label"],
                no_key, embeddings[no_key]["label"],
            ))

    # ── B: cross-pair Instagram comparisons ──────────────────────────────
    for vx, vy in combinations(INSTAGRAM_PAIRS, 2):
        mk_x = f"{vx}_Makeup";   no_x = f"{vx}_No_Makeup"
        mk_y = f"{vy}_Makeup";   no_y = f"{vy}_No_Makeup"
        if all(k in embeddings for k in [mk_x, no_x, mk_y, no_y]):
            pairs.append((
                f"{vx} makeup vs {vy} makeup",
                mk_x, embeddings[mk_x]["label"],
                mk_y, embeddings[mk_y]["label"],
            ))
            pairs.append((
                f"{vx} no-makeup vs {vy} no-makeup",
                no_x, embeddings[no_x]["label"],
                no_y, embeddings[no_y]["label"],
            ))
            pairs.append((
                f"{vx} makeup vs {vy} no-makeup",
                mk_x, embeddings[mk_x]["label"],
                no_y, embeddings[no_y]["label"],
            ))
            pairs.append((
                f"{vy} makeup vs {vx} no-makeup",
                mk_y, embeddings[mk_y]["label"],
                no_x, embeddings[no_x]["label"],
            ))

    # ── C: single-clip all-pairs ──────────────────────────────────────────
    single_keys = [k for k in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]
                   if k in embeddings]
    for ka, kb in combinations(single_keys, 2):
        pairs.append((
            f"{ka} vs {kb}",
            ka, embeddings[ka]["label"],
            kb, embeddings[kb]["label"],
        ))

    # ── D: single vs Instagram ────────────────────────────────────────────
    insta_keys = []
    for v in INSTAGRAM_PAIRS:
        for suffix in ("_Makeup", "_No_Makeup"):
            k = v + suffix
            if k in embeddings:
                insta_keys.append(k)

    for sk in single_keys:
        for ik in insta_keys:
            pairs.append((
                f"{sk} vs {ik}",
                sk, embeddings[sk]["label"],
                ik, embeddings[ik]["label"],
            ))

    return pairs


# =============================================================================
#  SECTION 11 — SIMILARITY REPORT
# =============================================================================

def write_similarity_report(pairs: list,
                             embeddings: dict,
                             out_dir: str):
    sep          = "=" * 70
    report_path  = os.path.join(out_dir, "similarity_report.txt")

    header_lines = [
        "Pipeline  : MTCNN -> SSAT -> AdaFace IR-18",
        f"SSAT      : {SSAT_WEIGHTS}",
        f"AdaFace   : {ADAFACE_ONNX}",
        f"Threshold : {COSINE_THRESHOLD}",
        f"Videos    : {len(ALL_KEYS)} clips  "
                    f"({len([k for k in ALL_KEYS if VIDEO_CATALOGUE[k]['type']=='single'])} single  "
                    f"+ {len(INSTAGRAM_PAIRS)} Instagram pairs)",
        "",
    ]

    with open(report_path, "w") as f:
        for line in header_lines:
            f.write(line + "\n")

        print(f"\n{sep}")
        print("  COSINE SIMILARITY ANALYSIS")
        print(sep)
        f.write(f"{sep}\n")
        f.write("  COSINE SIMILARITY ANALYSIS\n")
        f.write(f"{sep}\n\n")

        for title, key_a, label_a, key_b, label_b in pairs:
            vec_a   = embeddings[key_a]["vector"]
            vec_b   = embeddings[key_b]["vector"]
            score   = cosine_similarity(vec_a, vec_b)
            verdict = "SAME person" if score >= COSINE_THRESHOLD else "DIFFERENT person"

            lines = [
                f"  Comparison : {title}",
                f"  Video A    : {label_a}  [{key_a}]",
                f"  Video B    : {label_b}  [{key_b}]",
                f"  Score      : {score:.6f}",
                f"  Verdict    : {verdict}",
                sep,
            ]
            for line in lines:
                print(line)
                f.write(line.strip() + "\n")
            f.write("\n")

    print(f"\n  Report saved -> {report_path}")


# =============================================================================
#  MAIN
# =============================================================================

def main():
    print(f"Device        : {DEVICE}")
    print(f"SSAT weights  : {SSAT_WEIGHTS}")
    print(f"AdaFace ONNX  : {ADAFACE_ONNX}")
    print(f"\nVideo catalogue ({len(ALL_KEYS)} clips):")
    for key in ALL_KEYS:
        entry = VIDEO_CATALOGUE[key]
        print(f"  [{key:15s}]  {entry['path']}")
    print()

    # Validate all files exist before starting
    missing = []
    for key in ALL_KEYS:
        p = VIDEO_CATALOGUE[key]["path"]
        if not os.path.exists(p):
            missing.append(p)
    for p in [ADAFACE_ONNX, SSAT_WEIGHTS]:
        if not os.path.exists(p):
            missing.append(p)
    if missing:
        print("ERROR — required files not found:")
        for m in missing:
            print(f"  {m}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    write_worker_script()

    print("\nLoading MTCNN ...")
    detector = MTCNN(
        keep_all=True,
        device=DEVICE,
        min_face_size=MTCNN_MIN_FACE,
        thresholds=MTCNN_THRESHOLDS,
        post_process=False,
    )

    print("Loading AdaFace IR-18 ONNX ...")
    adaface_model = AdaFaceONNX(ADAFACE_ONNX)

    # ------------------------------------------------------------------
    # Processing order:
    #   1. Single clips (V1–V7)  — no SSAT
    #   2. For each Instagram pair:
    #        a. no-makeup clip first  (produces SSAT reference)
    #        b. makeup clip second    (consumes that reference)
    # ------------------------------------------------------------------

    embeddings = {}   # key -> {"vector": np.ndarray, "label": str}

    # ── Step 1: single clips ──────────────────────────────────────────────
    for key in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]:
        entry = VIDEO_CATALOGUE[key]
        vec, _ = process_video(
            video_path    = entry["path"],
            key           = key,
            entry         = entry,
            detector      = detector,
            adaface_model = adaface_model,
            out_dir       = OUTPUT_DIR,
            use_ssat      = False,   # SSAT trained for cosmetic makeup, skip here
        )
        embeddings[key] = {"vector": vec, "label": entry["label"]}

    # ── Step 2: Instagram makeup/nomakeup pairs ───────────────────────────
    for base in INSTAGRAM_PAIRS:
        no_key = f"{base}_No_Makeup"
        mk_key = f"{base}_Makeup"

        # 2a: no-makeup  (also produces the SSAT reference frame)
        no_entry = VIDEO_CATALOGUE[no_key]
        vec_no, ref_256_path = process_video(
            video_path    = no_entry["path"],
            key           = no_key,
            entry         = no_entry,
            detector      = detector,
            adaface_model = adaface_model,
            out_dir       = OUTPUT_DIR,
            use_ssat      = True,
        )
        embeddings[no_key] = {"vector": vec_no, "label": no_entry["label"]}

        # 2b: makeup  (uses the no-makeup reference from 2a)
        mk_entry = VIDEO_CATALOGUE[mk_key]
        vec_mk, _ = process_video(
            video_path           = mk_entry["path"],
            key                  = mk_key,
            entry                = mk_entry,
            detector             = detector,
            adaface_model        = adaface_model,
            out_dir              = OUTPUT_DIR,
            ref_nomakeup_256_path= ref_256_path,
            use_ssat             = True,
        )
        embeddings[mk_key] = {"vector": vec_mk, "label": mk_entry["label"]}

    # ── Build pairs and write report ─────────────────────────────────────
    pairs = build_comparison_pairs(embeddings)
    write_similarity_report(pairs, embeddings, OUTPUT_DIR)

    print(f"\nAll done.")
    print(f"  Outputs           -> {OUTPUT_DIR}/")
    print(f"  Master vectors    -> {OUTPUT_DIR}/*/master_vector.npy")
    print(f"  Similarity report -> {OUTPUT_DIR}/similarity_report.txt")
    print(f"  Total comparisons : {len(pairs)}")


if __name__ == "__main__":
    main()
