"""
V9 Instagram Makeup/No-Makeup Identity Verification Pipeline
=============================================================

Pipeline:
  Both Videos  -> MTCNN (detection + landmarks) -> Alignment 256x256
  Makeup video -> SSAT makeup removal            -> 256x256 clean face
  Both         -> Resize 112x112
  Both         -> AdaFace IR-18 ONNX             -> 512-d embedding
  Both         -> L2 normalisation               -> unit vector
                  Cosine similarity              -> SAME / DIFFERENT

FIX (v9-corrected):
  Previous versions spawned ssat_worker.py as a subprocess, which failed
  with ModuleNotFoundError because the child process had no SSAT directory
  on sys.path.  This version calls SSAT entirely in-process — sys.path is
  patched once at the top of this file and all SSAT imports are done here.
  No subprocess is created at any point.

Directory layout expected:
  BCH/
  ├── pipeline_v9.py                   <-- THIS FILE
  ├── Video_Dataset/
  │   ├── V9 Instagram Make up.mp4
  │   └── V9 Instagram No make up.mp4
  ├── SSAT/
  │   ├── model.py
  │   ├── networks.py
  │   ├── options.py
  │   ├── saver.py
  │   ├── dataset_makeup.py
  │   └── weights/
  │       └── 00999.pth
  └── adaface-onnx/
      └── weights/
          └── adaface_ir_18.onnx

Run from BCH/:
    python pipeline_v9.py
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

# =============================================================================
#  CRITICAL FIX: Add SSAT to sys.path BEFORE any SSAT imports.
#  All previous versions that spawned a subprocess failed because the worker
#  script inherited a clean sys.path with no SSAT directory on it.
#  By doing this once here, every subsequent import in this process works.
# =============================================================================

SSAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SSAT")
if SSAT_DIR not in sys.path:
    sys.path.insert(0, SSAT_DIR)

# SSAT imports — NO modifications to any SSAT file
from options import MakeupOptions
from model   import MakeupGAN

# =============================================================================
#  PATHS  (all relative to BCH/, except ADAFACE_ONNX which is absolute)
# =============================================================================

VIDEO_MAKEUP    = "Video_Dataset/V9 Instagram Make up.mp4"
VIDEO_NO_MAKEUP = "Video_Dataset/V9 Instagram No make up.mp4"

SSAT_WEIGHTS    = "SSAT/weights/00999.pth"
ADAFACE_ONNX    = "/home/victor/Documents/Desktop/Adaface/adaface-onnx/weights/adaface_ir_18.onnx"

OUTPUT_DIR      = "output_pipeline_v9"

# =============================================================================
#  CONFIG
# =============================================================================

FRAME_SKIP       = 2
FRAMES_PER_VIDEO = 20
CANDIDATE_POOL   = 150
BATCH_SIZE       = 8

SSAT_SIZE        = 256      # SSAT input/output resolution
ADAFACE_SIZE     = 112      # AdaFace input resolution

MTCNN_MIN_FACE   = 15
MTCNN_THRESHOLDS = [0.5, 0.6, 0.7]

COSINE_THRESHOLD = 0.75

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
#  CANONICAL LANDMARKS
#  Scaled from the standard 112x112 AdaFace dst points by factor 256/112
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
LANDMARK_COLOUR = {
    0: (  0, 255,   0),
    1: (  0, 255,   0),
    2: (  0,   0, 255),
    3: (255, 165,   0),
    4: (255, 165,   0),
}
LANDMARK_NAMES  = ["L-Eye", "R-Eye", "Nose", "M-L", "M-R"]
LANDMARK_RADIUS = 5


# =============================================================================
#  SECTION 1 — VIDEO UTILITIES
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
#  SECTION 2 — DRAWING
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
#  SECTION 3 — MTCNN: PICK SHARPEST FRAMES
# =============================================================================

def pick_sharp_frames(video_path: str, detector: MTCNN) -> list:
    """
    Sample CANDIDATE_POOL evenly-spaced frames, detect faces in batches,
    score by Laplacian sharpness, return top FRAMES_PER_VIDEO sorted
    chronologically.

    Each returned dict:
        frame_idx  int
        bgr_frame  np.ndarray   full upright frame
        boxes      np.ndarray
        probs      np.ndarray
        landmarks  np.ndarray   shape (N, 5, 2)
        sharpness  float
    """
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
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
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
#  SECTION 4 — FACE ALIGNMENT
# =============================================================================

def align_face_256(bgr_frame: np.ndarray,
                   landmarks: np.ndarray,
                   best_idx: int) -> np.ndarray:
    """
    Warp the face to a canonical 256×256 crop using skimage SimilarityTransform.
    Returns 256×256 BGR uint8, or None if estimation fails.
    SSAT requires 256×256 input.
    """
    src   = landmarks[best_idx].astype(np.float64)
    tform = skimage_transform.SimilarityTransform()
    if not tform.estimate(src, _DST_256):
        return None
    M = tform.params[:2]
    return cv2.warpAffine(
        bgr_frame, M, (SSAT_SIZE, SSAT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def align_face_112(bgr_frame: np.ndarray,
                   landmarks: np.ndarray,
                   best_idx: int) -> np.ndarray:
    """
    Warp the face directly to 112×112 (used for the no-makeup video
    which skips SSAT and goes straight to AdaFace).
    Returns 112×112 BGR uint8, or None if estimation fails.
    """
    src   = landmarks[best_idx].astype(np.float64)
    tform = skimage_transform.SimilarityTransform()
    if not tform.estimate(src, _DST_112):
        return None
    M = tform.params[:2]
    return cv2.warpAffine(
        bgr_frame, M, (ADAFACE_SIZE, ADAFACE_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


# =============================================================================
#  SECTION 5 — FACE PARSING
#
#  SSAT's model.test_pair() requires a face parsing tensor
#  (non_makeup_parse / makeup_parse) of shape (1, C, 256, 256).
#
#  We generate a minimal parse map using skin-tone segmentation in YCrCb.
#  This produces a single-channel map where channel 0 = skin region.
# =============================================================================

def build_parse_tensor(bgr_256: np.ndarray) -> torch.Tensor:
    """
    Build a minimal face parse tensor from a 256×256 BGR crop.

    Returns: torch.Tensor shape (1, 1, 256, 256) float32, values in [0, 1].
    The single channel represents the skin / face region mask.
    """
    ycrcb = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2YCrCb)
    mask  = (
        (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) &
        (ycrcb[:, :, 2] >= 77)  & (ycrcb[:, :, 2] <= 127) &
        (ycrcb[:, :, 0] >= 40)
    ).astype(np.float32)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)  # (1,1,256,256)
    return tensor.float()


# =============================================================================
#  SECTION 6 — SSAT WRAPPER
# =============================================================================

def load_ssat_model() -> MakeupGAN:
    """
    Load MakeupGAN with pre-trained weights.
    Uses MakeupOptions exactly as inference.py does — no modification to
    any SSAT file.

    NOTE: sys.path already has SSAT_DIR prepended at module load time,
    so MakeupOptions and MakeupGAN are importable in-process without any
    subprocess or path manipulation here.
    """
    parser = MakeupOptions()
    opts   = parser.parse()

    opts.phase          = 'test_pair'
    opts.dataroot       = './examples/images'
    opts.result_dir     = './inference_results/'
    opts.checkpoint_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'SSAT', 'weights'
    )

    if not torch.cuda.is_available():
        opts.gpu = -1

    model = MakeupGAN(opts)

    weight_path = os.path.join(opts.checkpoint_dir, '00999.pth')
    if not os.path.exists(weight_path):
        raise FileNotFoundError(
            f"SSAT weights not found at: {weight_path}\n"
            f"Download from Baidu Drive and place in SSAT/weights/00999.pth"
        )

    ep, total_it = model.resume(weight_path, False)
    model.eval()
    print(f"  [SSAT] Loaded weights: {weight_path}  (epoch={ep}, iter={total_it})")
    return model


def _to_device(model: MakeupGAN):
    """
    Return the correct torch device object from model.gpu.
    model.gpu can be an int (-1 = CPU, 0+ = CUDA) or already a device.
    """
    gpu = model.gpu
    if isinstance(gpu, torch.device):
        return gpu
    if isinstance(gpu, int):
        return torch.device("cpu") if gpu < 0 else torch.device(f"cuda:{gpu}")
    # fallback
    return torch.device("cpu")


def run_ssat_removal(model: MakeupGAN,
                     makeup_bgr_256: np.ndarray,
                     nomakeup_bgr_256: np.ndarray) -> np.ndarray:
    """
    Run SSAT makeup removal entirely in-process.

    SSAT performs makeup TRANSFER (non_makeup <- makeup style).
    For REMOVAL we use the symmetric property:
        non_makeup = makeup face   (source — has makeup)
        makeup     = no-makeup face (style reference — clean)
    SSAT then transfers the clean style onto the makeup face, which IS removal.

    Input  : two 256×256 BGR uint8 arrays
    Output : 256×256 BGR uint8 with makeup removed from makeup_bgr_256

    FIX: Previously this function was replaced by a subprocess call to
    ssat_worker.py which failed because the child process had no SSAT
    directory on sys.path.  This in-process implementation calls
    model.forward() directly — no subprocess, no path issue.
    """
    device = _to_device(model)

    def bgr_to_tensor(bgr: np.ndarray) -> torch.Tensor:
        """BGR uint8 256×256 -> (1,3,256,256) float32 in [-1,1]"""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        t   = torch.from_numpy(rgb / 255.0 * 2.0 - 1.0)
        return t.permute(2, 0, 1).unsqueeze(0)

    def tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
        """(1,3,256,256) float32 in [-1,1] -> BGR uint8 256×256"""
        arr = t.squeeze(0).permute(1, 2, 0).cpu().numpy()
        arr = np.clip((arr + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    makeup_t   = bgr_to_tensor(makeup_bgr_256).to(device)
    nomakeup_t = bgr_to_tensor(nomakeup_bgr_256).to(device)
    makeup_p   = build_parse_tensor(makeup_bgr_256).to(device)
    nomakeup_p = build_parse_tensor(nomakeup_bgr_256).to(device)

    with torch.no_grad():
        model.non_makeup       = nomakeup_t    # style reference (clean face)
        model.makeup           = makeup_t      # source (face with makeup)
        model.non_makeup_parse = nomakeup_p
        model.makeup_parse     = makeup_p
        model.transfer         = nomakeup_t    # not used at inference but required
        model.removal          = makeup_t      # not used at inference but required
        model.forward()

        # z_removal holds the makeup-removed 256×256 output
        removed = model.z_removal

    return tensor_to_bgr(removed)


# =============================================================================
#  SECTION 7 — ADAFACE IR-18 ONNX
# =============================================================================

class AdaFaceONNX:
    """
    AdaFace IR-18 ONNX wrapper.
    Preprocessing: (pixel / 255.0 - 0.5) / 0.5  -> [-1,1], BGR channel order.
    Output: (512,) float32 raw embedding.
    """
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
        print(f"  [AdaFace] Loaded ONNX  ({self.session.get_providers()[0]})")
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
    """
    Stack per-frame raw embeddings, L2-normalise each, average,
    then re-normalise to produce one master unit vector.
    Returns (512,) float32 numpy array.
    """
    stacked  = torch.tensor(np.stack(raw_embeddings))
    normed   = F.normalize(stacked, p=2, dim=1)
    averaged = normed.mean(dim=0)
    master   = F.normalize(averaged.unsqueeze(0), p=2, dim=1)
    return master.squeeze(0).numpy()


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Dot product of two unit vectors = cosine similarity."""
    return float(np.dot(v1, v2))


def self_consistency(embeddings: list) -> float:
    """Average pairwise cosine similarity across per-frame embeddings."""
    stacked = torch.tensor(np.stack(embeddings))
    normed  = F.normalize(stacked, p=2, dim=1)
    n = normed.shape[0]
    if n < 2:
        return 1.0
    sim   = torch.mm(normed, normed.T)
    upper = sim.triu(diagonal=1)
    return float(upper.sum() / (n * (n - 1) / 2))


# =============================================================================
#  SECTION 9 — PER-VIDEO PROCESSING
# =============================================================================

def process_video_makeup(video_path: str,
                          label: str,
                          detector: MTCNN,
                          ssat_model: MakeupGAN,
                          adaface_model: AdaFaceONNX,
                          ref_nomakeup_frame: np.ndarray,
                          out_dir: str) -> tuple:
    """
    Process the MAKEUP video:
      MTCNN -> align 256x256 -> SSAT removal (using ref no-makeup frame)
           -> resize 112x112 -> AdaFace -> fuse -> master vector

    ref_nomakeup_frame: one representative 256×256 aligned no-makeup crop
    used as the style reference for SSAT.

    Returns (master_vector np.ndarray, aligned_crops list)
    """
    print(f"\n{'='*60}")
    print(f"  Processing MAKEUP video: {video_path}")
    print(f"{'='*60}")

    crops_dir = os.path.join(out_dir, label, "aligned_crops_256x256")
    ssat_dir  = os.path.join(out_dir, label, "ssat_removed_256x256")
    adaf_dir  = os.path.join(out_dir, label, "adaface_crops_112x112")
    for d in [crops_dir, ssat_dir, adaf_dir]:
        os.makedirs(d, exist_ok=True)

    selected = pick_sharp_frames(video_path, detector)
    if not selected:
        raise RuntimeError("No usable frames found in makeup video.")

    raw_embeddings = []
    saved_crops    = []
    ssat_ok        = 0
    ssat_fallback  = 0

    for rank, item in enumerate(selected, start=1):
        fi        = item["frame_idx"]
        boxes     = item["boxes"]
        landmarks = item["landmarks"]
        bgr_frame = item["bgr_frame"]

        # ── Phase 3: Align to 256×256 ──────────────────────────────────────
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        best  = int(np.argmax(areas))
        aligned_256 = align_face_256(bgr_frame, landmarks, best)
        if aligned_256 is None:
            print(f"  [SKIP] Alignment failed frame {fi}")
            continue

        cv2.imwrite(
            os.path.join(crops_dir, f"rank{rank:02d}_frame{fi:06d}.png"),
            aligned_256,
        )

        # ── Phase 4: SSAT makeup removal (in-process, no subprocess) ───────
        print(f"  [SSAT] Removing makeup: rank={rank:02d} frame={fi}", end="  ")
        try:
            removed_256 = run_ssat_removal(ssat_model, aligned_256, ref_nomakeup_frame)
            ssat_ok += 1
            print("OK")
        except Exception as e:
            ssat_fallback += 1
            print(f"FAILED ({e}) — using raw aligned crop")
            removed_256 = aligned_256

        cv2.imwrite(
            os.path.join(ssat_dir, f"rank{rank:02d}_frame{fi:06d}_removed.png"),
            removed_256,
        )

        # ── Phase 5: Resize 256×256 -> 112×112 ────────────────────────────
        crop_112 = cv2.resize(removed_256, (ADAFACE_SIZE, ADAFACE_SIZE),
                              interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(
            os.path.join(adaf_dir, f"rank{rank:02d}_frame{fi:06d}_112.png"),
            crop_112,
        )

        # ── Phase 6: AdaFace embedding ─────────────────────────────────────
        emb = adaface_model(crop_112)
        raw_embeddings.append(emb)
        saved_crops.append((fi, crop_112))

    if not raw_embeddings:
        raise RuntimeError("No embeddings produced for makeup video.")

    print(f"\n  [SSAT] Successful removals : {ssat_ok}/{len(selected)}")
    if ssat_fallback:
        print(f"  [SSAT] Fallbacks (raw crop): {ssat_fallback}/{len(selected)}")

    # ── Phase 7 + 8: L2 norm + fusion ─────────────────────────────────────
    master      = fuse_embeddings(raw_embeddings)
    consistency = self_consistency(raw_embeddings)
    norm        = float(np.linalg.norm(master))

    print(f"  [AdaFace] Frames embedded : {len(raw_embeddings)}/{len(selected)}")
    print(f"  [AdaFace] Master L2 norm  : {norm:.6f}  "
          f"({'OK' if abs(norm - 1.0) < 1e-4 else 'WARNING'})")
    print(f"  [AdaFace] Self-consistency: {consistency:.4f}")

    np.save(os.path.join(out_dir, label, "master_vector.npy"), master)
    return master, saved_crops


def process_video_nomakeup(video_path: str,
                            label: str,
                            detector: MTCNN,
                            adaface_model: AdaFaceONNX,
                            out_dir: str) -> tuple:
    """
    Process the NO-MAKEUP video:
      MTCNN -> align 112×112 (skip SSAT) -> AdaFace -> fuse -> master vector

    Also returns one representative 256×256 aligned crop to use as the
    SSAT style reference for the makeup video.

    Returns (master_vector np.ndarray, ref_256 np.ndarray, aligned_crops list)
    """
    print(f"\n{'='*60}")
    print(f"  Processing NO-MAKEUP video: {video_path}")
    print(f"{'='*60}")

    adaf_dir = os.path.join(out_dir, label, "adaface_crops_112x112")
    ref_dir  = os.path.join(out_dir, label, "aligned_crops_256x256")
    for d in [adaf_dir, ref_dir]:
        os.makedirs(d, exist_ok=True)

    selected = pick_sharp_frames(video_path, detector)
    if not selected:
        raise RuntimeError("No usable frames found in no-makeup video.")

    raw_embeddings = []
    saved_crops    = []
    ref_256        = None

    for rank, item in enumerate(selected, start=1):
        fi        = item["frame_idx"]
        boxes     = item["boxes"]
        landmarks = item["landmarks"]
        bgr_frame = item["bgr_frame"]

        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        best  = int(np.argmax(areas))

        # ── 256×256 crop for SSAT reference ────────────────────────────────
        if ref_256 is None:
            aligned_256 = align_face_256(bgr_frame, landmarks, best)
            if aligned_256 is not None:
                ref_256 = aligned_256
                cv2.imwrite(
                    os.path.join(ref_dir, f"ref_frame{fi:06d}_256.png"),
                    ref_256,
                )
                print(f"  [Ref] Saved 256×256 SSAT reference from frame {fi}")

        # ── 112×112 crop for AdaFace (no-makeup skips SSAT) ────────────────
        crop_112 = align_face_112(bgr_frame, landmarks, best)
        if crop_112 is None:
            print(f"  [SKIP] Alignment failed frame {fi}")
            continue

        cv2.imwrite(
            os.path.join(adaf_dir, f"rank{rank:02d}_frame{fi:06d}_112.png"),
            crop_112,
        )

        # ── AdaFace embedding ───────────────────────────────────────────────
        emb = adaface_model(crop_112)
        raw_embeddings.append(emb)
        saved_crops.append((fi, crop_112))

    if not raw_embeddings:
        raise RuntimeError("No embeddings produced for no-makeup video.")

    if ref_256 is None:
        raise RuntimeError("Could not extract a 256×256 reference frame "
                           "from no-makeup video for SSAT.")

    # ── Phase 7 + 8: L2 norm + fusion ─────────────────────────────────────
    master      = fuse_embeddings(raw_embeddings)
    consistency = self_consistency(raw_embeddings)
    norm        = float(np.linalg.norm(master))

    print(f"  [AdaFace] Frames embedded : {len(raw_embeddings)}/{len(selected)}")
    print(f"  [AdaFace] Master L2 norm  : {norm:.6f}  "
          f"({'OK' if abs(norm - 1.0) < 1e-4 else 'WARNING'})")
    print(f"  [AdaFace] Self-consistency: {consistency:.4f}")

    np.save(os.path.join(out_dir, label, "master_vector.npy"), master)
    return master, ref_256, saved_crops


# =============================================================================
#  SECTION 10 — SIMILARITY REPORT
# =============================================================================

def print_similarity_report(label_a: str, vec_a: np.ndarray,
                             label_b: str, vec_b: np.ndarray,
                             out_dir: str) -> float:
    score   = cosine_similarity(vec_a, vec_b)
    verdict = "SAME person" if score >= COSINE_THRESHOLD else "DIFFERENT person"
    sep     = "=" * 60

    report = [
        sep,
        "  COSINE SIMILARITY RESULT",
        sep,
        f"  Video A (makeup)    : {label_a}",
        f"  Video B (no-makeup) : {label_b}",
        f"  Score               : {score:.6f}",
        f"  Threshold           : {COSINE_THRESHOLD}",
        f"  Verdict             : {verdict}",
        sep,
    ]

    for line in report:
        print(line)

    report_path = os.path.join(out_dir, "similarity_report.txt")
    with open(report_path, "w") as f:
        f.write("Pipeline : MTCNN -> SSAT (makeup removal) -> AdaFace IR-18\n")
        f.write(f"Model    : SSAT  weights = SSAT/weights/00999.pth\n")
        f.write(f"Model    : AdaFace weights = {ADAFACE_ONNX}\n\n")
        for line in report:
            f.write(line.strip() + "\n")

    print(f"\n  Report saved -> {report_path}")
    return score


# =============================================================================
#  MAIN
# =============================================================================

def main():
    print(f"Device        : {DEVICE}")
    print(f"SSAT dir      : {SSAT_DIR}")
    print(f"SSAT weights  : {SSAT_WEIGHTS}")
    print(f"AdaFace ONNX  : {ADAFACE_ONNX}")
    print(f"Makeup video  : {VIDEO_MAKEUP}")
    print(f"No-makeup vid : {VIDEO_NO_MAKEUP}")
    print()

    # Validate inputs
    for path in [VIDEO_MAKEUP, VIDEO_NO_MAKEUP, ADAFACE_ONNX]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

    if not os.path.exists(SSAT_DIR):
        raise FileNotFoundError(
            f"SSAT directory not found: {SSAT_DIR}\n"
            f"Expected layout: BCH/SSAT/model.py, BCH/SSAT/options.py, ..."
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load models ──────────────────────────────────────────────────────────
    print("Loading MTCNN ...")
    detector = MTCNN(
        keep_all=True,
        device=DEVICE,
        min_face_size=MTCNN_MIN_FACE,
        thresholds=MTCNN_THRESHOLDS,
        post_process=False,
    )

    print("Loading AdaFace IR-18 ONNX ...")
    adaface_model = AdaFaceONNX(ADAFACE_ONNX)

    print("Loading SSAT MakeupGAN ...")
    ssat_model = load_ssat_model()

    # ── Step 1: Process NO-MAKEUP video first (need 256×256 ref for SSAT) ───
    label_b = "V9_No_Makeup"
    vec_b, ref_nomakeup_256, _ = process_video_nomakeup(
        video_path    = VIDEO_NO_MAKEUP,
        label         = label_b,
        detector      = detector,
        adaface_model = adaface_model,
        out_dir       = OUTPUT_DIR,
    )

    # ── Step 2: Process MAKEUP video ─────────────────────────────────────────
    label_a = "V9_Makeup"
    vec_a, _ = process_video_makeup(
        video_path         = VIDEO_MAKEUP,
        label              = label_a,
        detector           = detector,
        ssat_model         = ssat_model,
        adaface_model      = adaface_model,
        ref_nomakeup_frame = ref_nomakeup_256,
        out_dir            = OUTPUT_DIR,
    )

    # ── Step 3: Cosine Similarity ─────────────────────────────────────────────
    print()
    score = print_similarity_report(label_a, vec_a, label_b, vec_b, OUTPUT_DIR)

    print(f"\nAll done.")
    print(f"  Aligned crops (256)   -> {OUTPUT_DIR}/{label_a}/aligned_crops_256x256/")
    print(f"  SSAT removed  (256)   -> {OUTPUT_DIR}/{label_a}/ssat_removed_256x256/")
    print(f"  AdaFace crops (112)   -> {OUTPUT_DIR}/{label_a}/adaface_crops_112x112/")
    print(f"  No-makeup crops (112) -> {OUTPUT_DIR}/{label_b}/adaface_crops_112x112/")
    print(f"  Master vectors        -> {OUTPUT_DIR}/*/master_vector.npy")
    print(f"  Similarity report     -> {OUTPUT_DIR}/similarity_report.txt")


if __name__ == "__main__":
    main()
