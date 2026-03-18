"""
Batch runner for BCH cosine-similarity pipeline across many videos.

Uses the current logic in pipeline_v9.py:
- Face detection/landmarks: MTCNN
- Alignment: 256x256 for SSAT, then 112x112 for AdaFace
- SSAT: subprocess worker (no SSAT imports in main process)
- AdaFace: ONNX embeddings + L2 normalize + average fusion

Outputs:
- Per-video master vector: <OUT_DIR>/<label>/master_vector.npy
- Per-pair report:         <OUT_DIR>/reports/<A>_vs_<B>.txt
- SSAT triptych images:    <OUT_DIR>/<label>/ssat_triptych_rank01.png
"""

from __future__ import annotations

import os
import glob
import cv2
import numpy as np

from facenet_pytorch import MTCNN

import pipeline_v9 as p9


OUT_DIR = "output_batch_all_videos"


VIDEO_PATHS = [
    # V1 - V5 : original set (Victor - beard / no beard)
    "Video_Dataset/Android .mp4",
    "Video_Dataset/Android no beard version 2.mp4",
    "Video_Dataset/IOS.mov",
    "Video_Dataset/IOS M-No Beard .mov",
    "Video_Dataset/Android video 5.mp4",
    # V6 - V7 : different people
    "Video_Dataset/IOS -Sha V6 .MOV",
    "Video_Dataset/IOS - Rusl V7.mov",
    # V8 - V13 : Instagram makeup / no-makeup pairs
    "Video_Dataset/V8 instagram Make up.mp4",
    "Video_Dataset/V8 instagram No make up.mp4",
    "Video_Dataset/V9 Instagram Make up.mp4",
    "Video_Dataset/V9 Instagram No make up.mp4",
    "Video_Dataset/V10 Instagram Make up.mp4",
    "Video_Dataset/V10 Instagram No make up.mp4",
    "Video_Dataset/V11 instagram Make up.mp4",
    "Video_Dataset/V11 instagram No make up.mp4",
    "Video_Dataset/V12 instagram Make up.mp4",
    "Video_Dataset/V12 instagram No make up.mp4",
    "Video_Dataset/V13 instagram Make up.mp4",
    "Video_Dataset/V13 instagram No make up.mp4",
]


PAIRS = [
    # Beard / no-beard (best-effort)
    ("Android_Beard", "Video_Dataset/Android .mp4", "Android_No_Beard", "Video_Dataset/Android no beard version 2.mp4"),
    ("IOS_Beard", "Video_Dataset/IOS.mov", "IOS_No_Beard", "Video_Dataset/IOS M-No Beard .mov"),
    # Different people (expect low similarity)
    ("V6_Sha", "Video_Dataset/IOS -Sha V6 .MOV", "V7_Rusl", "Video_Dataset/IOS - Rusl V7.mov"),
    # Instagram pairs
    ("V8_Makeup", "Video_Dataset/V8 instagram Make up.mp4", "V8_No_Makeup", "Video_Dataset/V8 instagram No make up.mp4"),
    ("V9_Makeup", "Video_Dataset/V9 Instagram Make up.mp4", "V9_No_Makeup", "Video_Dataset/V9 Instagram No make up.mp4"),
    ("V10_Makeup", "Video_Dataset/V10 Instagram Make up.mp4", "V10_No_Makeup", "Video_Dataset/V10 Instagram No make up.mp4"),
    ("V11_Makeup", "Video_Dataset/V11 instagram Make up.mp4", "V11_No_Makeup", "Video_Dataset/V11 instagram No make up.mp4"),
    ("V12_Makeup", "Video_Dataset/V12 instagram Make up.mp4", "V12_No_Makeup", "Video_Dataset/V12 instagram No make up.mp4"),
    ("V13_Makeup", "Video_Dataset/V13 instagram Make up.mp4", "V13_No_Makeup", "Video_Dataset/V13 instagram No make up.mp4"),
]


def _ensure_exists(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(path)


def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _load_master(label: str) -> np.ndarray | None:
    p = os.path.join(OUT_DIR, label, "master_vector.npy")
    if not os.path.exists(p):
        return None
    return np.load(p).astype(np.float32)


def _find_reference_png(label: str) -> str | None:
    ref_dir = os.path.join(OUT_DIR, label, "ssat_reference_256x256")
    hits = sorted(glob.glob(os.path.join(ref_dir, "*.png")))
    return hits[0] if hits else None


def _write_report(path: str, lines: list[str]) -> None:
    _safe_mkdir(os.path.dirname(path))
    with open(path, "w") as f:
        for line in lines:
            f.write(line.rstrip() + "\n")


def _cos(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.dot(v1, v2))

def _sanitize_label(video_path: str) -> str:
    base = os.path.basename(video_path)
    name, _ext = os.path.splitext(base)
    keep = []
    for ch in name:
        if ch.isalnum():
            keep.append(ch)
        else:
            keep.append("_")
    label = "".join(keep)
    while "__" in label:
        label = label.replace("__", "_")
    return label.strip("_")


def _make_triptych(out_path: str, ref_path: str, inp_path: str, ssat_path: str) -> None:
    ref = cv2.imread(ref_path)
    inp = cv2.imread(inp_path)
    out = cv2.imread(ssat_path)
    if ref is None or inp is None or out is None:
        return

    # Ensure same height/width (should already be 256x256).
    ref = cv2.resize(ref, (256, 256), interpolation=cv2.INTER_AREA)
    inp = cv2.resize(inp, (256, 256), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (256, 256), interpolation=cv2.INTER_AREA)

    canvas = np.hstack([ref, inp, out])
    bar_h = 34
    bar = np.zeros((bar_h, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, "Reference (No-Makeup)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, "Input Frame", (256 + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, "SSAT Output", (512 + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    canvas = np.vstack([bar, canvas])

    cv2.imwrite(out_path, canvas)


def _process_pair(
    detector: MTCNN,
    adaface: p9.AdaFaceONNX,
    label_a: str,
    video_a: str,
    label_b: str,
    video_b: str,
) -> tuple[np.ndarray, np.ndarray]:
    # Step 1: process "no-makeup"/reference side first; this writes the SSAT reference image.
    vec_b = _load_master(label_b)
    ref_256 = _find_reference_png(label_b)
    if vec_b is None or ref_256 is None:
        vec_b, ref_256 = p9.process_video_nomakeup(
            video_path=video_b,
            label=label_b,
            detector=detector,
            adaface_model=adaface,
            out_dir=OUT_DIR,
        )

    # Step 2: process A using B's reference.
    vec_a = _load_master(label_a)
    if vec_a is None:
        vec_a = p9.process_video_makeup(
            video_path=video_a,
            label=label_a,
            detector=detector,
            adaface_model=adaface,
            ref_nomakeup_256_path=ref_256,
            out_dir=OUT_DIR,
        )

    # Step 3: produce a representative SSAT triptych image for each side (rank01 if present).
    # A-side triptych.
    a_in = sorted(glob.glob(os.path.join(OUT_DIR, label_a, "aligned_crops_256x256", "rank01_*.png")))
    a_out = sorted(glob.glob(os.path.join(OUT_DIR, label_a, "ssat_removed_256x256", "rank01_*_removed.png")))
    if a_in and a_out and ref_256:
        _make_triptych(
            out_path=os.path.join(OUT_DIR, label_a, "ssat_triptych_rank01.png"),
            ref_path=ref_256,
            inp_path=a_in[0],
            ssat_path=a_out[0],
        )

    # B-side triptych.
    b_in = sorted(glob.glob(os.path.join(OUT_DIR, label_b, "aligned_crops_256x256", "rank01_*.png")))
    b_out = sorted(glob.glob(os.path.join(OUT_DIR, label_b, "ssat_processed_256x256", "rank01_*_ssat.png")))
    if b_in and b_out and ref_256:
        _make_triptych(
            out_path=os.path.join(OUT_DIR, label_b, "ssat_triptych_rank01.png"),
            ref_path=ref_256,
            inp_path=b_in[0],
            ssat_path=b_out[0],
        )

    # Pair report.
    score = _cos(vec_a, vec_b)
    report_lines = [
        "=" * 60,
        "COSINE SIMILARITY RESULT",
        "=" * 60,
        f"Video A (makeup)    : {label_a}",
        f"Video B (no-makeup) : {label_b}",
        f"Score   : {score:.6f}",
        f"Thresh  : {p9.COSINE_THRESHOLD}",
        f"Verdict : {'SAME' if score >= p9.COSINE_THRESHOLD else 'DIFFERENT'}",
        "=" * 60,
        "",
        f"SSAT weights : {p9.SSAT_WEIGHTS}",
        f"AdaFace ONNX : {p9.ADAFACE_ONNX}",
    ]
    _write_report(os.path.join(OUT_DIR, "reports", f"{label_a}_vs_{label_b}.txt"), report_lines)

    return vec_a, vec_b


def _process_single(detector: MTCNN, adaface: p9.AdaFaceONNX, label: str, video: str) -> np.ndarray:
    vec = _load_master(label)
    if vec is not None:
        return vec
    vec, _ref_256 = p9.process_video_nomakeup(
        video_path=video,
        label=label,
        detector=detector,
        adaface_model=adaface,
        out_dir=OUT_DIR,
    )

    ref_256 = _find_reference_png(label)
    b_in = sorted(glob.glob(os.path.join(OUT_DIR, label, "aligned_crops_256x256", "rank01_*.png")))
    b_out = sorted(glob.glob(os.path.join(OUT_DIR, label, "ssat_processed_256x256", "rank01_*_ssat.png")))
    if ref_256 and b_in and b_out:
        _make_triptych(
            out_path=os.path.join(OUT_DIR, label, "ssat_triptych_rank01.png"),
            ref_path=ref_256,
            inp_path=b_in[0],
            ssat_path=b_out[0],
        )

    return vec


def main() -> None:
    # Validate inputs.
    for p in VIDEO_PATHS:
        _ensure_exists(p)
    _ensure_exists(p9.SSAT_WEIGHTS)
    _ensure_exists(p9.ADAFACE_ONNX)

    _safe_mkdir(OUT_DIR)
    p9.write_worker_script()

    detector = MTCNN(
        keep_all=True,
        device=p9.DEVICE,
        min_face_size=p9.MTCNN_MIN_FACE,
        thresholds=p9.MTCNN_THRESHOLDS,
        post_process=False,
    )
    adaface = p9.AdaFaceONNX(p9.ADAFACE_ONNX)

    # Process all defined pairs and cache vectors.
    vectors: dict[str, np.ndarray] = {}
    used_videos: set[str] = set()
    for label_a, video_a, label_b, video_b in PAIRS:
        vec_a, vec_b = _process_pair(detector, adaface, label_a, video_a, label_b, video_b)
        vectors[label_a] = vec_a
        vectors[label_b] = vec_b
        used_videos.add(video_a)
        used_videos.add(video_b)

    # Process any remaining videos (self-reference through SSAT).
    for vp in VIDEO_PATHS:
        if vp in used_videos:
            continue
        label = _sanitize_label(vp)
        vectors[label] = _process_single(detector, adaface, label, vp)

    # Specific analysis requested (V9 vs V13, cross combinations).
    def _req(a: str, b: str) -> str:
        if a not in vectors or b not in vectors:
            return f"{a} vs {b}: missing vectors"
        return f"{a} vs {b}: {(_cos(vectors[a], vectors[b])):.6f}"

    requested = [
        _req("V9_Makeup", "V13_Makeup"),
        _req("V9_No_Makeup", "V13_No_Makeup"),
        _req("V9_Makeup", "V13_No_Makeup"),
        _req("V13_Makeup", "V9_No_Makeup"),
    ]
    _write_report(os.path.join(OUT_DIR, "requested_cosine_analysis.txt"), requested)
    for line in requested:
        print(line)

    # Optional: full cosine matrix across all processed labels (pair-derived).
    labels = sorted(vectors.keys())
    mat = np.zeros((len(labels), len(labels)), dtype=np.float32)
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            mat[i, j] = _cos(vectors[a], vectors[b])
    np.save(os.path.join(OUT_DIR, "cosine_matrix.npy"), mat)
    _write_report(os.path.join(OUT_DIR, "cosine_labels.txt"), labels)


if __name__ == "__main__":
    main()
