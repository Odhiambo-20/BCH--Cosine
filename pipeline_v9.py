"""
V10 Full-Dataset Identity Verification Pipeline  — OPTIMISED
=============================================================

Key changes vs V10 (subprocess version):
  1. SSAT loaded ONCE in-process  — no subprocess launch per frame.
     240 subprocess launches × ~2-4 min each = the 16-hour budget.
     Loading the GAN from disk takes ~30 s once; in-memory forward
     passes take milliseconds.

  2. SSAT batched per video  — all aligned crops for a clip are
     stacked into a single tensor and forwarded together, cutting
     per-frame overhead (Python loop, CUDA sync, etc.).

  3. AdaFace batched  — all 20 crops go through ONNX in one call
     instead of 20 serial calls.

  4. SSAT circular-import fix (kept, but restructured):
     SSAT/model.py imports networks; SSAT/networks.py imports model.
     We sys.path.insert + change cwd to SSAT/ at startup, exactly as
     the worker script did, so the imports resolve the same way —
     but now they happen once in the main process, not 240 times in
     child processes.

Covers all 13 video sources:
  V1–V5  : single-clip (Victor beard / no-beard variants)
  V6–V7  : single-clip different identities (Sha, Rusl)
  V8–V13 : Instagram makeup / no-makeup pairs

Directory layout expected (unchanged):
  BCH/
  +-  pipeline_v10_fast.py     <-- THIS FILE  (run from BCH/)
  +-  Video_Dataset/  ...
  +-  SSAT/
  |   +-  model.py, networks.py, options.py, saver.py, dataset_makeup.py
  |   +-  weights/00999.pth
  +-  adaface-onnx/weights/adaface_ir_18.onnx

Run from BCH/:
    python3 pipeline_v10_fast.py
"""

# =============================================================================
#  CIRCULAR-IMPORT FIX — must happen before any SSAT import
#
#  SSAT uses bare imports ("import networks", "import model").  These only
#  resolve if SSAT/ is on sys.path AND is the working directory.  We do
#  this once here, in the main process, so the imports work for the life
#  of the program without any subprocess.
# =============================================================================

import os, sys

_BCH_DIR  = os.path.abspath(os.path.dirname(__file__))
_SSAT_DIR = os.path.join(_BCH_DIR, "SSAT")

# Put SSAT/ first on sys.path so "import networks" / "import model" resolve.
if _SSAT_DIR not in sys.path:
    sys.path.insert(0, _SSAT_DIR)

# Change working directory to SSAT/ for the duration of the run.
# SSAT's MakeupOptions.parse() (argparse) and some internal file lookups
# expect relative paths anchored to SSAT/.
os.chdir(_SSAT_DIR)

# ── Now safe to import SSAT modules ──────────────────────────────────────────
import torch
import torch.nn.functional as F
import numpy as np

# Monkeypatch init_net BEFORE MakeupGAN is instantiated so it runs on CPU
# (SSAT upstream hardcodes CUDA; we want CPU compatibility).
import networks as _ssat_networks
import model   as _ssat_model

def _init_net_cpu(net, gpu, init_type="normal", gain=0.02):
    net.to(torch.device("cpu"))
    _ssat_networks.init_weights(net, init_type, gain)
    return net

_ssat_networks.init_net = _init_net_cpu
_ssat_model.init_net    = _init_net_cpu

from options import MakeupOptions

# ── Standard library / third-party ───────────────────────────────────────────
import cv2
import json
import subprocess
import onnxruntime as ort
from skimage import transform as skimage_transform
from facenet_pytorch import MTCNN
from itertools import combinations

# =============================================================================
#  PATHS  (cwd is now SSAT/, so all relative paths must go through _BCH_DIR)
# =============================================================================

SSAT_WEIGHTS  = os.path.join(_SSAT_DIR, "weights", "00999.pth")
ADAFACE_ONNX  = "/home/victor/Documents/Desktop/Adaface/adaface-onnx/weights/adaface_ir_18.onnx"

OUTPUT_DIR    = os.path.join(_BCH_DIR, "output_pipeline_v10_fast")

# =============================================================================
#  VIDEO CATALOGUE
# =============================================================================

VIDEO_CATALOGUE = {
    "V1": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/Android .mp4"),
        "label": "V1 (Android beard)",
    },
    "V2": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/Android no beard version 2.mp4"),
        "label": "V2 (Android no-beard)",
    },
    "V3": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/IOS.mov"),
        "label": "V3 (iOS beard)",
    },
    "V4": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/IOS M-No Beard .mov"),
        "label": "V4 (iOS no-beard)",
    },
    "V5": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/Android video 5.mp4"),
        "label": "V5 (Android extra)",
    },
    "V6": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/IOS -Sha V6 .MOV"),
        "label": "V6 (Sha)",
    },
    "V7": {
        "type": "single",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/IOS - Rusl V7.mov"),
        "label": "V7 (Rusl)",
    },
    "V8_Makeup": {
        "type": "makeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V8 instagram Make up.mp4"),
        "label": "V8 (Instagram makeup)",
        "nomakeup_partner": "V8_No_Makeup",
    },
    "V8_No_Makeup": {
        "type": "nomakeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V8 instagram No make up.mp4"),
        "label": "V8 (Instagram no-makeup)",
    },
    "V9_Makeup": {
        "type": "makeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V9 Instagram Make up.mp4"),
        "label": "V9 (Instagram makeup)",
        "nomakeup_partner": "V9_No_Makeup",
    },
    "V9_No_Makeup": {
        "type": "nomakeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V9 Instagram No make up.mp4"),
        "label": "V9 (Instagram no-makeup)",
    },
    "V10_Makeup": {
        "type": "makeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V10 Instagram Make up.mp4"),
        "label": "V10 (Instagram makeup)",
        "nomakeup_partner": "V10_No_Makeup",
    },
    "V10_No_Makeup": {
        "type": "nomakeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V10 Instagram No make up.mp4"),
        "label": "V10 (Instagram no-makeup)",
    },
    "V11_Makeup": {
        "type": "makeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V11 instagram Make up.mp4"),
        "label": "V11 (Instagram makeup)",
        "nomakeup_partner": "V11_No_Makeup",
    },
    "V11_No_Makeup": {
        "type": "nomakeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V11 instagram No make up.mp4"),
        "label": "V11 (Instagram no-makeup)",
    },
    "V12_Makeup": {
        "type": "makeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V12 instagram Make up.mp4"),
        "label": "V12 (Instagram makeup)",
        "nomakeup_partner": "V12_No_Makeup",
    },
    "V12_No_Makeup": {
        "type": "nomakeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V12 instagram No make up.mp4"),
        "label": "V12 (Instagram no-makeup)",
    },
    "V13_Makeup": {
        "type": "makeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V13 instagram Make up.mp4"),
        "label": "V13 (Instagram makeup)",
        "nomakeup_partner": "V13_No_Makeup",
    },
    "V13_No_Makeup": {
        "type": "nomakeup",
        "path": os.path.join(_BCH_DIR, "Video_Dataset/V13 instagram No make up.mp4"),
        "label": "V13 (Instagram no-makeup)",
    },
}

ALL_KEYS = [
    "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8_Makeup",  "V8_No_Makeup",
    "V9_Makeup",  "V9_No_Makeup",
    "V10_Makeup", "V10_No_Makeup",
    "V11_Makeup", "V11_No_Makeup",
    "V12_Makeup", "V12_No_Makeup",
    "V13_Makeup", "V13_No_Makeup",
]

INSTAGRAM_PAIRS = ["V8", "V9", "V10", "V11", "V12", "V13"]

# =============================================================================
#  CONFIG
# =============================================================================

FRAMES_PER_VIDEO = 20
CANDIDATE_POOL   = 150
BATCH_SIZE       = 8         # MTCNN detection batch
SSAT_BATCH_SIZE  = 4         # max frames per SSAT forward pass (VRAM/RAM budget)

SSAT_SIZE    = 256
ADAFACE_SIZE = 112

MTCNN_MIN_FACE   = 15
MTCNN_THRESHOLDS = [0.5, 0.6, 0.7]

COSINE_THRESHOLD = 0.75

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SSAT_DEVICE = torch.device("cpu")   # SSAT always on CPU (upstream CUDA assertion)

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
#  SECTION 1 — LOAD SSAT ONCE
# =============================================================================

def load_ssat() -> _ssat_model.MakeupGAN:
    """
    Load MakeupGAN weights once into memory.
    All subsequent SSAT calls reuse this instance — no subprocess, no reload.
    """
    print(f"\nLoading SSAT GAN (once) from {SSAT_WEIGHTS} ...")
    parser = MakeupOptions()

    # argparse reads sys.argv — clear it so MakeupOptions.parse() uses defaults
    _saved_argv = sys.argv[:]
    sys.argv    = sys.argv[:1]
    opts        = parser.parse()
    sys.argv    = _saved_argv

    opts.phase          = "test_pair"
    opts.dataroot       = "./examples/images"
    opts.result_dir     = "./inference_results/"
    opts.checkpoint_dir = "./weights"
    opts.gpu            = -1   # force CPU path

    model = _ssat_model.MakeupGAN(opts)

    ckpt = torch.load(SSAT_WEIGHTS, map_location="cpu")
    model.enc_content.load_state_dict(ckpt["enc_c"])
    model.enc_makeup.load_state_dict(ckpt["enc_a"])
    model.enc_semantic.load_state_dict(ckpt["enc_s"])
    model.transformer.load_state_dict(ckpt["enc_trans"])
    model.gen.load_state_dict(ckpt["gen"])
    model.eval()
    print(f"  [SSAT] Loaded  epoch={ckpt['ep']}  device={SSAT_DEVICE}")
    return model


# =============================================================================
#  SECTION 2 — SSAT HELPERS
# =============================================================================

def _bgr_to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    t   = torch.from_numpy(rgb / 255.0 * 2.0 - 1.0)
    return t.permute(2, 0, 1)   # C×H×W


def _build_parse(bgr: np.ndarray) -> torch.Tensor:
    """Skin-mask broadcast to 18-channel parse tensor (SSAT semantic encoder)."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask  = (
        (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) &
        (ycrcb[:, :, 2] >= 77)  & (ycrcb[:, :, 2] <= 127) &
        (ycrcb[:, :, 0] >= 40)
    ).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    return torch.from_numpy(mask).unsqueeze(0).repeat(18, 1, 1)   # 18×H×W


def _tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    arr = t.permute(1, 2, 0).detach().cpu().numpy()
    arr = np.clip((arr + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def run_ssat_batch(ssat_model: _ssat_model.MakeupGAN,
                   makeup_crops: list,
                   ref_nomakeup_bgr: np.ndarray) -> list:
    """
    Apply SSAT makeup removal to a list of aligned 256×256 BGR crops.

    makeup_crops    : list of np.ndarray  (BGR 256×256)
    ref_nomakeup_bgr: one np.ndarray      (BGR 256×256, the style reference)

    Returns list of np.ndarray (BGR 256×256, makeup-removed).

    Processing is done in sub-batches of SSAT_BATCH_SIZE to avoid OOM.
    """
    ref_t      = _bgr_to_tensor(ref_nomakeup_bgr)          # C×H×W
    ref_parse  = _build_parse(ref_nomakeup_bgr)             # 18×H×W
    results    = []

    for start in range(0, len(makeup_crops), SSAT_BATCH_SIZE):
        chunk = makeup_crops[start : start + SSAT_BATCH_SIZE]
        N     = len(chunk)

        # Build batched tensors   B×C×H×W / B×18×H×W
        mk_batch    = torch.stack([_bgr_to_tensor(c)  for c in chunk]).to(SSAT_DEVICE)
        mk_parse_b  = torch.stack([_build_parse(c)    for c in chunk]).to(SSAT_DEVICE)
        ref_batch   = ref_t.unsqueeze(0).expand(N, -1, -1, -1).to(SSAT_DEVICE)
        ref_parse_b = ref_parse.unsqueeze(0).expand(N, -1, -1, -1).to(SSAT_DEVICE)

        with torch.no_grad():
            ssat_model.non_makeup       = mk_batch
            ssat_model.makeup           = ref_batch
            ssat_model.non_makeup_parse = mk_parse_b
            ssat_model.makeup_parse     = ref_parse_b
            ssat_model.transfer         = ref_batch
            ssat_model.removal          = mk_batch
            ssat_model.forward()
            removed_batch = ssat_model.z_removal   # B×C×H×W

        for i in range(N):
            results.append(_tensor_to_bgr(removed_batch[i]))

    return results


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
#  SECTION 4 — MTCNN: PICK SHARPEST FRAMES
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

    def _flush():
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
            _flush()

    _flush()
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
#  SECTION 5 — FACE ALIGNMENT
# =============================================================================

def align_face_256(bgr_frame: np.ndarray,
                   landmarks:  np.ndarray,
                   best_idx:   int) -> np.ndarray | None:
    src   = landmarks[best_idx].astype(np.float64)
    tform = skimage_transform.SimilarityTransform()
    if not tform.estimate(src, _DST_256):
        return None
    M = tform.params[:2]
    return cv2.warpAffine(bgr_frame, M, (SSAT_SIZE, SSAT_SIZE),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


# =============================================================================
#  SECTION 6 — ADAFACE IR-18 ONNX  (batched)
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

    def _preprocess_one(self, bgr: np.ndarray) -> np.ndarray:
        x = bgr.astype(np.float32)
        x = (x / 255.0 - 0.5) / 0.5
        return x.transpose(2, 0, 1)   # C×H×W

    def embed_batch(self, bgr_crops: list) -> np.ndarray:
        """
        bgr_crops : list of np.ndarray  (BGR 112×112)
        Returns   : np.ndarray  shape (N, 512)  — one raw embedding per crop.
        """
        batch = np.stack([self._preprocess_one(c) for c in bgr_crops]
                         ).astype(np.float32)    # N×C×H×W
        out   = self.session.run(None, {self.input_name: batch})
        return out[0].astype(np.float32)          # N×512

    def __call__(self, bgr_112: np.ndarray) -> np.ndarray:
        """Single-image convenience wrapper (kept for backward compat)."""
        return self.embed_batch([bgr_112])[0]


# =============================================================================
#  SECTION 7 — EMBEDDING FUSION + SIMILARITY
# =============================================================================

def fuse_embeddings(raw_embeddings: np.ndarray) -> np.ndarray:
    """
    raw_embeddings : (N, 512) numpy array or list of 512-d vectors.
    Returns a single L2-normalised master vector.
    """
    stacked  = torch.tensor(np.asarray(raw_embeddings))
    normed   = F.normalize(stacked, p=2, dim=1)
    averaged = normed.mean(dim=0)
    master   = F.normalize(averaged.unsqueeze(0), p=2, dim=1)
    return master.squeeze(0).numpy()


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.dot(v1, v2))


def self_consistency(raw_embeddings: np.ndarray) -> float:
    stacked = torch.tensor(np.asarray(raw_embeddings))
    normed  = F.normalize(stacked, p=2, dim=1)
    n = normed.shape[0]
    if n < 2:
        return 1.0
    sim   = torch.mm(normed, normed.T)
    upper = sim.triu(diagonal=1)
    return float(upper.sum() / (n * (n - 1) / 2))


# =============================================================================
#  SECTION 8 — GENERIC VIDEO PROCESSOR  (single + makeup + nomakeup)
# =============================================================================

def process_video(video_path:            str,
                  key:                   str,
                  entry:                 dict,
                  detector:              MTCNN,
                  adaface_model:         AdaFaceONNX,
                  out_dir:               str,
                  ssat_model_instance:   _ssat_model.MakeupGAN | None = None,
                  ref_nomakeup_bgr:      np.ndarray | None = None):
    """
    Process one video clip.

    Returns
    -------
    master_vec       : np.ndarray  512-d L2-normalised master embedding
    ref_nomakeup_bgr : np.ndarray | None
                       First good 256×256 aligned crop — returned only for
                       nomakeup / single clips so the caller can pass it as
                       the SSAT style reference for the matching makeup clip.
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

    # ── 1. MTCNN: pick sharpest frames ───────────────────────────────────
    selected = pick_sharp_frames(video_path, detector)
    if not selected:
        raise RuntimeError(f"No usable frames in {video_path}")

    # ── 2. Align all selected frames to 256×256 ───────────────────────────
    aligned_crops   = []   # list of (rank, fi, bgr_256)
    first_ref_256   = None

    for rank, item in enumerate(selected, start=1):
        fi        = item["frame_idx"]
        boxes     = item["boxes"]
        landmarks = item["landmarks"]
        bgr_frame = item["bgr_frame"]

        areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
        best  = int(np.argmax(areas))

        aligned_256 = align_face_256(bgr_frame, landmarks, best)
        if aligned_256 is None:
            print(f"  [SKIP] Alignment failed frame {fi}")
            continue

        aligned_path = os.path.join(crops_dir, f"rank{rank:02d}_frame{fi:06d}.png")
        cv2.imwrite(aligned_path, aligned_256)
        aligned_crops.append((rank, fi, aligned_256))

        if first_ref_256 is None and vtype in ("nomakeup", "single"):
            first_ref_256 = aligned_256
            ref_path = os.path.join(ref_dir, f"ref_frame{fi:06d}_256.png")
            cv2.imwrite(ref_path, aligned_256)
            print(f"  [Ref] 256×256 reference saved from frame {fi}")

    if not aligned_crops:
        raise RuntimeError(f"No aligned crops produced for {video_path}")

    # ── 3. SSAT: batched makeup removal (only for Instagram pairs) ────────
    just_bgr = [c[2] for c in aligned_crops]

    if ssat_model_instance is not None and vtype in ("makeup", "nomakeup"):
        # Choose the style reference:
        #   makeup  -> partner's no-makeup reference (passed in by caller)
        #   nomakeup -> this video's own first aligned crop
        ref_bgr = ref_nomakeup_bgr if vtype == "makeup" else first_ref_256

        if ref_bgr is None:
            print("  [WARN] No SSAT reference available; using raw crops")
            processed_crops = just_bgr
        else:
            print(f"  [SSAT] Running batched removal on {len(just_bgr)} crops ...",
                  flush=True)
            processed_crops = run_ssat_batch(ssat_model_instance, just_bgr, ref_bgr)
            # Save SSAT outputs for inspection
            for (rank, fi, _), proc in zip(aligned_crops, processed_crops):
                ssat_path = os.path.join(
                    ssat_dir, f"rank{rank:02d}_frame{fi:06d}_ssat.png")
                cv2.imwrite(ssat_path, proc)
    else:
        # Single clips (V1–V7): skip SSAT, use raw aligned crops
        processed_crops = just_bgr

    # ── 4. Resize to 112×112 ─────────────────────────────────────────────
    crops_112 = []
    for (rank, fi, _), proc in zip(aligned_crops, processed_crops):
        c112 = cv2.resize(proc, (ADAFACE_SIZE, ADAFACE_SIZE),
                          interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(
            os.path.join(adaf_dir, f"rank{rank:02d}_frame{fi:06d}_112.png"),
            c112)
        crops_112.append(c112)

    # ── 5. AdaFace: embed entire batch in one ONNX call ───────────────────
    raw_emb = adaface_model.embed_batch(crops_112)   # shape (N, 512)
    master  = fuse_embeddings(raw_emb)
    consist = self_consistency(raw_emb)
    norm    = float(np.linalg.norm(master))

    print(f"\n  [AdaFace] Embedded    : {len(raw_emb)}/{len(selected)}")
    print(f"  [AdaFace] L2 norm     : {norm:.6f}  "
          f"({'OK' if abs(norm - 1.0) < 1e-4 else 'WARNING'})")
    print(f"  [AdaFace] Consistency : {consist:.4f}")

    np.save(os.path.join(out_dir, key, "master_vector.npy"), master)
    return master, first_ref_256


# =============================================================================
#  SECTION 9 — BUILD ALL COMPARISON PAIRS
# =============================================================================

def build_comparison_pairs(embeddings: dict) -> list:
    pairs = []

    # A: intra-pair same-person (Vx makeup vs Vx no-makeup)
    for v in INSTAGRAM_PAIRS:
        mk_key = f"{v}_Makeup"
        no_key = f"{v}_No_Makeup"
        if mk_key in embeddings and no_key in embeddings:
            pairs.append((
                f"{v} makeup vs {v} no-makeup  [SAME PERSON]",
                mk_key, embeddings[mk_key]["label"],
                no_key, embeddings[no_key]["label"],
            ))

    # B: all cross-pair Instagram combos
    for vx, vy in combinations(INSTAGRAM_PAIRS, 2):
        mk_x = f"{vx}_Makeup";  no_x = f"{vx}_No_Makeup"
        mk_y = f"{vy}_Makeup";  no_y = f"{vy}_No_Makeup"
        if all(k in embeddings for k in [mk_x, no_x, mk_y, no_y]):
            pairs.append((f"{vx} makeup vs {vy} makeup",
                          mk_x, embeddings[mk_x]["label"],
                          mk_y, embeddings[mk_y]["label"]))
            pairs.append((f"{vx} no-makeup vs {vy} no-makeup",
                          no_x, embeddings[no_x]["label"],
                          no_y, embeddings[no_y]["label"]))
            pairs.append((f"{vx} makeup vs {vy} no-makeup",
                          mk_x, embeddings[mk_x]["label"],
                          no_y, embeddings[no_y]["label"]))
            pairs.append((f"{vy} makeup vs {vx} no-makeup",
                          mk_y, embeddings[mk_y]["label"],
                          no_x, embeddings[no_x]["label"]))

    # C: single-clip all-pairs (V1–V7)
    single_keys = [k for k in ["V1","V2","V3","V4","V5","V6","V7"]
                   if k in embeddings]
    for ka, kb in combinations(single_keys, 2):
        pairs.append((f"{ka} vs {kb}",
                      ka, embeddings[ka]["label"],
                      kb, embeddings[kb]["label"]))

    # D: single vs Instagram
    insta_keys = []
    for v in INSTAGRAM_PAIRS:
        for suffix in ("_Makeup", "_No_Makeup"):
            k = v + suffix
            if k in embeddings:
                insta_keys.append(k)

    for sk in single_keys:
        for ik in insta_keys:
            pairs.append((f"{sk} vs {ik}",
                          sk, embeddings[sk]["label"],
                          ik, embeddings[ik]["label"]))

    return pairs


# =============================================================================
#  SECTION 10 — SIMILARITY REPORT
# =============================================================================

def write_similarity_report(pairs: list, embeddings: dict, out_dir: str):
    sep         = "=" * 70
    report_path = os.path.join(out_dir, "similarity_report.txt")

    header_lines = [
        "Pipeline  : MTCNN -> SSAT (in-process, batched) -> AdaFace IR-18",
        f"SSAT      : {SSAT_WEIGHTS}",
        f"AdaFace   : {ADAFACE_ONNX}",
        f"Threshold : {COSINE_THRESHOLD}",
        f"Videos    : {len(ALL_KEYS)} clips  "
            f"({len([k for k in ALL_KEYS if VIDEO_CATALOGUE[k]['type']=='single'])} single"
            f" + {len(INSTAGRAM_PAIRS)} Instagram pairs)",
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
    print(f"SSAT device   : {SSAT_DEVICE}")
    print(f"SSAT weights  : {SSAT_WEIGHTS}")
    print(f"AdaFace ONNX  : {ADAFACE_ONNX}")
    print(f"\nVideo catalogue ({len(ALL_KEYS)} clips):")
    for key in ALL_KEYS:
        entry = VIDEO_CATALOGUE[key]
        print(f"  [{key:15s}]  {entry['path']}")
    print()

    # Validate files exist before any heavy work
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

    # ── Load models ONCE ─────────────────────────────────────────────────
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

    # SSAT loaded once — this is the key optimisation.
    # All 240 per-frame subprocess launches from the V9/V10 pipeline are
    # replaced by a single model load here.
    ssat_gan = load_ssat()

    # ── Process all videos ───────────────────────────────────────────────
    embeddings = {}   # key -> {"vector": np.ndarray, "label": str}

    # Step 1: single clips — no SSAT
    for key in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]:
        entry = VIDEO_CATALOGUE[key]
        vec, _ = process_video(
            video_path          = entry["path"],
            key                 = key,
            entry               = entry,
            detector            = detector,
            adaface_model       = adaface_model,
            out_dir             = OUTPUT_DIR,
            ssat_model_instance = None,   # skip SSAT for single clips
        )
        embeddings[key] = {"vector": vec, "label": entry["label"]}

    # Step 2: Instagram pairs — no-makeup first (produces ref), then makeup
    for base in INSTAGRAM_PAIRS:
        no_key = f"{base}_No_Makeup"
        mk_key = f"{base}_Makeup"

        # 2a: no-makeup — produces ref_256 used as SSAT style reference
        no_entry = VIDEO_CATALOGUE[no_key]
        vec_no, ref_256 = process_video(
            video_path          = no_entry["path"],
            key                 = no_key,
            entry               = no_entry,
            detector            = detector,
            adaface_model       = adaface_model,
            out_dir             = OUTPUT_DIR,
            ssat_model_instance = ssat_gan,
            ref_nomakeup_bgr    = None,   # self-reference for nomakeup clips
        )
        embeddings[no_key] = {"vector": vec_no, "label": no_entry["label"]}

        # 2b: makeup — consumes ref_256 from 2a
        mk_entry = VIDEO_CATALOGUE[mk_key]
        vec_mk, _ = process_video(
            video_path          = mk_entry["path"],
            key                 = mk_key,
            entry               = mk_entry,
            detector            = detector,
            adaface_model       = adaface_model,
            out_dir             = OUTPUT_DIR,
            ssat_model_instance = ssat_gan,
            ref_nomakeup_bgr    = ref_256,   # partner's reference
        )
        embeddings[mk_key] = {"vector": vec_mk, "label": mk_entry["label"]}

    # ── Build all pairs and write report ─────────────────────────────────
    pairs = build_comparison_pairs(embeddings)
    write_similarity_report(pairs, embeddings, OUTPUT_DIR)

    print(f"\nAll done.")
    print(f"  Outputs           -> {OUTPUT_DIR}/")
    print(f"  Master vectors    -> {OUTPUT_DIR}/*/master_vector.npy")
    print(f"  Similarity report -> {OUTPUT_DIR}/similarity_report.txt")
    print(f"  Total comparisons : {len(pairs)}")


if __name__ == "__main__":
    main()
