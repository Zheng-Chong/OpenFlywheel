"""Reusable Video -> Unified COLMAP -> 3DGS/2DGS -> Metric BEV & Mesh Prior pipeline.

Designed for 5090 Slurm GPU nodes (PyTorch 2.8+ / CUDA 12.8 + pycolmap + gsplat) to produce
metric-calibrated 1F/2F orthographic BEV maps, elevation sections, depth-fused surface meshes,
and globally consistent reference camera poses that guide clean OpenUSD scene authoring.

Subcommands:
    extract  Extract sharp keyframes from walkthrough videos + inject exact reference photos.
    sfm      Run unified pycolmap SfM (SIFT + GPU SIFT-VLAD retrieval + sequential matching).
    train    Undistort COLMAP model and train 3DGS / 2DGS via gsplat with exposure compensation.
    prior    Calibrate Gravity/Manhattan/Metric Sim(3), render layered BEV orthophotos & sections,
             export depth-fused dense point cloud / mesh prior, and dump aligned camera poses.
    all      Run extract -> sfm -> train -> prior end-to-end.

Example (5090 Slurm GPU job):
    python scripts/scenes/reconstruct_3dgs.py all \\
        --videos "path/to/videos/capture_*.MP4" \\
        --reference-dir real2sim/scenes/real_scene4_school/reference \\
        --work-dir "$OFW_JOB_DIR/scene-3dgs" \\
        --steps 20000 --mode 3dgs
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time

import numpy as np

# ----------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("[cmd]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def parse_clip_fps_overrides(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not raw:
        return out
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def parse_clip_windows(raw: str) -> dict[str, list[tuple[float, float, float | None, float | None]]]:
    """Parse `--clip-windows` e.g. '0001:0-235@1.1:10,0004:0-8.5@10:4.0'."""
    out: dict[str, list[tuple[float, float, float | None, float | None]]] = {}
    if not raw:
        return out
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid clip window '{item}': expected '<clip>:<start>-<end>[@fps[:min_sharp]]'")
        clip_id, rest = item.split(":", 1)
        clip_id = clip_id.strip()
        w_fps: float | None = None
        w_sharp: float | None = None
        if "@" in rest:
            span_part, rate_part = rest.split("@", 1)
            if ":" in rate_part:
                fps_s, sharp_s = rate_part.split(":", 1)
                w_fps = float(fps_s) if fps_s.strip() else None
                w_sharp = float(sharp_s) if sharp_s.strip() else None
            else:
                w_fps = float(rate_part) if rate_part.strip() else None
        else:
            span_part = rest
        if "-" not in span_part:
            raise ValueError(f"Invalid window span '{span_part}' in '{item}': expected '<start>-<end>'")
        s_str, e_str = span_part.split("-", 1)
        t_start, t_end = float(s_str), float(e_str)
        if t_end <= t_start or t_start < 0.0:
            raise ValueError(f"Invalid time bounds [{t_start}, {t_end}] in '{item}'")
        out.setdefault(clip_id, []).append((t_start, t_end, w_fps, w_sharp))
    for cid in out:
        out[cid].sort(key=lambda w: w[0])
    return out


def parse_ref_filter(raw: str) -> set[str] | None:
    """Parse comma-separated reference stem filter (returns None when unfiltered)."""
    if not raw or not raw.strip():
        return None
    stems = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        st = Path(tok).stem
        if st.startswith("ref_"):
            st = st[len("ref_") :]
        stems.add(st)
    return stems or None


def _clip_id_from_stem(stem: str, seen: set[str] | None = None) -> str:
    """Derive a collision-free clip id from a video filename stem."""
    parts = stem.split("_")
    cid = parts[2] if len(parts) >= 3 and parts[0].upper() == "DJI" and parts[2].isdigit() else stem
    if seen is not None:
        if cid in seen:
            cid = stem
        base = cid
        suffix = 2
        while cid in seen:
            cid = f"{base}_{suffix}"
            suffix += 1
        seen.add(cid)
    return cid


def _clip_id_from_image_name(name: str) -> str:
    """Recover the clip id from an extracted image filename (<clip_id>_<idx>.jpg or ref_*)."""
    if name.startswith("ref_"):
        return "ref"
    stem = Path(name).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


# ----------------------------------------------------------------------------- stage 1: extract


def stage_extract(args: argparse.Namespace) -> Path:
    import cv2

    work = Path(args.work_dir).resolve()
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work / "extract_manifest.json"

    video_paths = sorted(glob.glob(args.videos))
    if not video_paths:
        raise FileNotFoundError(f"No videos matched pattern: {args.videos}")

    w_out, h_out = map(int, args.size.split("x"))
    overrides = parse_clip_fps_overrides(args.clip_fps)
    clip_windows = parse_clip_windows(getattr(args, "clip_windows", ""))
    ref_filter = parse_ref_filter(getattr(args, "refs", ""))
    default_fps = float(args.fps)
    short_clip_sec = float(args.short_clip_sec)
    short_clip_fps = float(args.short_clip_fps)

    records = []
    total_saved = 0
    seen_clip_ids: set[str] = set()

    for vp_str in video_paths:
        vp = Path(vp_str)
        stem = vp.stem
        # Extract short clip id (e.g. "0001" from "DJI_20261128093551_0001_D"), disambiguating collisions
        clip_id = _clip_id_from_stem(stem, seen_clip_ids)
        if clip_windows and clip_id not in clip_windows:
            continue

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {vp}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = n_frames / max(src_fps, 1e-3)

        default_target_fps = overrides.get(clip_id, short_clip_fps if duration <= short_clip_sec else default_fps)
        windows = clip_windows.get(clip_id) or [(0.0, duration + 1.0, None, None)]

        saved_clip = 0
        win_idx = 0
        for t_start, t_end, w_fps, w_sharp in windows:
            target_fps = w_fps if w_fps is not None else default_target_fps
            min_sharp = w_sharp if w_sharp is not None else float(args.min_sharpness)
            win_frames = max(1, int(round(src_fps / target_fps)))
            probe_step = max(1, win_frames // 3)
            f_start = max(0, int(round(t_start * src_fps)))
            f_end = min(n_frames, int(math.ceil(t_end * src_fps)))
            if f_end <= f_start:
                continue

            print(
                f"[extract] {vp.name} [{t_start:.1f}-{min(t_end, duration):.1f}s / {duration:.1f}s @ {src_fps:.1f}fps] "
                f"-> target {target_fps:.2f} fps (window={win_frames} frames, min_sharp={min_sharp:.1f})",
                flush=True,
            )

            cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
            best_score = -1.0
            best_frame = None
            best_fidx = 0
            fidx = f_start

            while fidx < f_end:
                ret, frame = cap.read()
                if not ret:
                    break
                in_win = (fidx - f_start) % win_frames
                if in_win % probe_step == 0:
                    small = cv2.resize(frame, (w_out, h_out), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    if score > best_score:
                        best_score = score
                        best_frame = small
                        best_fidx = fidx
                if in_win == win_frames - 1:
                    if best_frame is not None and best_score >= min_sharp:
                        fname = f"{clip_id}_{win_idx:04d}.jpg"
                        cv2.imwrite(str(img_dir / fname), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                        records.append(
                            dict(
                                file=fname, video=vp.name, clip=clip_id, frame=best_fidx, sharpness=round(best_score, 1)
                            )
                        )
                        saved_clip += 1
                        total_saved += 1
                    win_idx += 1
                    best_score = -1.0
                    best_frame = None
                fidx += 1

            if best_frame is not None and best_score >= min_sharp:
                fname = f"{clip_id}_{win_idx:04d}.jpg"
                cv2.imwrite(str(img_dir / fname), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                records.append(
                    dict(file=fname, video=vp.name, clip=clip_id, frame=best_fidx, sharpness=round(best_score, 1))
                )
                saved_clip += 1
                total_saved += 1
                win_idx += 1

        cap.release()
        print(f"  -> saved {saved_clip} sharp frames", flush=True)

    # Inject exact reference photos so they get solved directly in the unified COLMAP frame
    ref_count = 0
    seen_refs: set[str] = set()
    if args.reference_dir:
        ref_dir = Path(args.reference_dir)
        for rp in sorted(ref_dir.glob("*.jpg")):
            if ref_filter is not None and rp.stem not in ref_filter:
                continue
            img = cv2.imread(str(rp))
            if img is None:
                continue
            if (img.shape[1], img.shape[0]) != (w_out, h_out):
                img = cv2.resize(img, (w_out, h_out), interpolation=cv2.INTER_AREA)
            fname = f"ref_{rp.name}"
            cv2.imwrite(str(img_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 96])
            records.append(dict(file=fname, video="reference", clip="ref", frame=-1, sharpness=-1.0))
            seen_refs.add(rp.stem)
            ref_count += 1
        if ref_filter is not None:
            missing_refs = sorted(ref_filter - seen_refs)
            if missing_refs:
                raise FileNotFoundError(f"Requested --refs not found in {ref_dir}: {missing_refs}")
        print(f"[extract] injected {ref_count} exact reference photos from {ref_dir}", flush=True)

    manifest = dict(
        size=[w_out, h_out],
        total_video_frames=total_saved,
        total_ref_frames=ref_count,
        total_images=total_saved + ref_count,
        records=records,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[extract] total images: {total_saved + ref_count} -> {img_dir}", flush=True)
    return img_dir


# ----------------------------------------------------------------------------- stage 2: unified COLMAP SfM


def _build_vlad_pairs(
    db_path: Path,
    pairs_path: Path,
    seq_overlap: int = 20,
    top_k: int = 35,
    ref_top_k: int = 80,
    n_clusters: int = 128,
) -> int:
    """Compute GPU SIFT-VLAD global descriptors from COLMAP database.db and write image pair list."""
    import torch

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    rows = cur.execute("SELECT image_id, name FROM images ORDER BY name").fetchall()
    id_to_name = {int(r[0]): str(r[1]) for r in rows}
    ordered_ids = [int(r[0]) for r in rows]
    n_imgs = len(ordered_ids)
    print(f"[sfm-vlad] building global retrieval pairs for {n_imgs} images...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    desc_list: list[np.ndarray] = []
    valid_ids: list[int] = []
    sample_pool: list[np.ndarray] = []
    rng = np.random.default_rng(42)

    for img_id in ordered_ids:
        row = cur.execute("SELECT rows, cols, data FROM descriptors WHERE image_id = ?", (img_id,)).fetchone()
        if row is None or row[0] == 0:
            desc_list.append(np.zeros((0, 128), dtype=np.float32))
            valid_ids.append(img_id)
            continue
        arr = np.frombuffer(row[2], dtype=np.uint8).reshape(int(row[0]), int(row[1])).astype(np.float32)
        # RootSIFT normalization
        arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-7
        arr = np.sqrt(np.maximum(arr, 0.0))
        desc_list.append(arr)
        valid_ids.append(img_id)
        if len(arr) > 0:
            k_sub = min(120, len(arr))
            idx = rng.choice(len(arr), size=k_sub, replace=False)
            sample_pool.append(arr[idx])
    conn.close()

    if n_imgs <= 1 or not sample_pool:
        pairs_path.write_text("", encoding="utf-8")
        print(f"[sfm-vlad] insufficient images/descriptors ({n_imgs} imgs); wrote 0 pairs -> {pairs_path}", flush=True)
        return 0

    # Fast GPU k-means for SIFT codebook
    pool = torch.from_numpy(np.concatenate(sample_pool, axis=0)).to(device)
    perm = torch.randperm(pool.shape[0], device=device)[:n_clusters]
    centers = pool[perm].clone()
    for _ in range(15):
        # Chunked distance to avoid OOM
        assigns = []
        for s in range(0, pool.shape[0], 16384):
            chunk = pool[s : s + 16384]
            d = torch.cdist(chunk, centers)
            assigns.append(d.argmin(dim=1))
        a = torch.cat(assigns, dim=0)
        new_c = torch.zeros_like(centers)
        counts = torch.bincount(a, minlength=n_clusters).clamp(min=1).unsqueeze(1).float()
        new_c.index_add_(0, a, pool)
        centers = new_c / counts
        centers = centers / (centers.norm(dim=1, keepdim=True) + 1e-7)

    # Compute BoW / TF-IDF + compressed VLAD vector per image
    bow = torch.zeros((n_imgs, n_clusters), device=device, dtype=torch.float32)
    for i, arr in enumerate(desc_list):
        if len(arr) == 0:
            continue
        t = torch.from_numpy(arr).to(device)
        idx = torch.cdist(t, centers).argmin(dim=1)
        hist = torch.bincount(idx, minlength=n_clusters).float()
        bow[i] = hist
    df = (bow > 0).float().sum(dim=0).clamp(min=1.0)
    idf = torch.log(float(n_imgs) / df)
    tfidf = bow * idf
    tfidf = tfidf / (tfidf.norm(dim=1, keepdim=True) + 1e-7)

    sim = (tfidf @ tfidf.T).cpu().numpy()
    np.fill_diagonal(sim, -1.0)

    pairs: set[tuple[str, str]] = set()
    names = [id_to_name[i] for i in ordered_ids]

    # 1) Sequential + quadratic overlap within each clip
    clip_groups: dict[str, list[str]] = {}
    for nm in names:
        if nm.startswith("ref_"):
            continue
        clip = _clip_id_from_image_name(nm)
        clip_groups.setdefault(clip, []).append(nm)
    for clip, clist in clip_groups.items():
        n = len(clist)
        for i in range(n):
            for step in list(range(1, seq_overlap + 1)) + [seq_overlap * 2, seq_overlap * 3]:
                j = i + step
                if j < n:
                    a, b = (clist[i], clist[j]) if clist[i] < clist[j] else (clist[j], clist[i])
                    pairs.add((a, b))

    # 2) Visual retrieval top-K across ALL clips (connects 1F <-> stairwell <-> 2F and cross-clip loops)
    for i, nm in enumerate(names):
        is_ref = nm.startswith("ref_")
        if is_ref and n_imgs <= 250:
            nbrs = np.arange(n_imgs)
        else:
            k = ref_top_k if is_ref else top_k
            k = min(k, n_imgs - 1)
            if k <= 0:
                continue
            nbrs = np.argpartition(sim[i], -k)[-k:]
        for j in nbrs:
            if j == i:
                continue
            if (not is_ref) and sim[i, j] <= 0.05:
                continue
            a, b = (nm, names[j]) if nm < names[j] else (names[j], nm)
            pairs.add((a, b))

    # 3) Also match all ref_* images with each other
    refs = [nm for nm in names if nm.startswith("ref_")]
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            a, b = (refs[i], refs[j]) if refs[i] < refs[j] else (refs[j], refs[i])
            pairs.add((a, b))

    with pairs_path.open("w", encoding="utf-8") as f:
        for a, b in sorted(pairs):
            f.write(f"{a} {b}\n")
    print(f"[sfm-vlad] wrote {len(pairs)} candidate pairs -> {pairs_path}", flush=True)
    return len(pairs)


def _cam_from_world_mat(im) -> np.ndarray:
    """Return 3x4 world-to-camera matrix across pycolmap 3.x/4.x APIs."""
    cfw = im.cam_from_world
    if callable(cfw):
        cfw = cfw()
    return np.asarray(cfw.matrix(), dtype=np.float64)


def _c2w_mat(im) -> np.ndarray:
    """Return 4x4 camera-to-world matrix."""
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :4] = _cam_from_world_mat(im)
    return np.linalg.inv(w2c)


def _summarize_reconstructions(maps: dict, sfm_dir: Path) -> list[dict]:
    """Build and persist `sfm_summary.json` from pycolmap Reconstruction dict {model_id: Reconstruction}."""
    summary = []
    for mid, rec in sorted(maps.items()):
        img_names = [im.name for im in rec.images.values()]
        refs = sorted(n for n in img_names if n.startswith("ref_"))
        clips: dict[str, int] = {}
        for n in img_names:
            c = _clip_id_from_image_name(n)
            clips[c] = clips.get(c, 0) + 1
        cam = next(iter(rec.cameras.values()))
        info = dict(
            model_id=int(mid),
            num_images=len(img_names),
            num_points3d=len(rec.points3D),
            num_refs=len(refs),
            refs=refs,
            clips=clips,
            camera_model=str(cam.model),
            width=int(cam.width),
            height=int(cam.height),
            params=[float(x) for x in cam.params],
        )
        summary.append(info)
        print(
            f"  Model {mid}: {info['num_images']} imgs, {info['num_points3d']} pts3D, "
            f"{info['num_refs']} refs, clips={clips}",
            flush=True,
        )

    summary.sort(key=lambda x: x["num_images"], reverse=True)
    (sfm_dir / "sfm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def stage_sfm(args: argparse.Namespace) -> Path:
    import pycolmap

    work = Path(args.work_dir).resolve()
    img_dir = work / "images"
    sfm_dir = work / "sfm"
    sparse_dir = sfm_dir / "sparse"
    if args.reuse_sfm and sparse_dir.exists() and any(sparse_dir.iterdir()):
        if not (sfm_dir / "sfm_summary.json").exists():
            recovered = {}
            for mdir in sorted(sparse_dir.iterdir()):
                if mdir.is_dir() and (mdir / "images.bin").is_file() and mdir.name.isdigit():
                    recovered[int(mdir.name)] = pycolmap.Reconstruction(str(mdir))
            if recovered:
                print(f"[sfm] recovering sfm_summary.json for {len(recovered)} model(s) in {sparse_dir}", flush=True)
                _summarize_reconstructions(recovered, sfm_dir)
        if (sfm_dir / "sfm_summary.json").exists():
            print(f"[sfm] reusing existing COLMAP reconstruction in {sparse_dir}", flush=True)
            return sparse_dir
    if sparse_dir.exists() and not args.reuse_sfm:
        shutil.rmtree(sfm_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    db_path = sfm_dir / "database.db"
    pairs_path = sfm_dir / "pairs.txt"

    t0 = time.time()
    print(f"[sfm] pycolmap {pycolmap.__version__}, extracting SIFT features...", flush=True)

    reader_opts = pycolmap.ImageReaderOptions()
    if hasattr(reader_opts, "camera_model"):
        reader_opts.camera_model = "OPENCV"
    cam_params_raw = getattr(args, "camera_params", "")
    if cam_params_raw and hasattr(reader_opts, "camera_params"):
        reader_opts.camera_params = ",".join(s.strip() for s in cam_params_raw.split(",") if s.strip())
    if hasattr(pycolmap, "FeatureExtractionOptions"):
        ext_opts = pycolmap.FeatureExtractionOptions()
        if hasattr(ext_opts, "sift"):
            ext_opts.sift.max_num_features = int(args.max_features)
        if hasattr(ext_opts, "num_threads"):
            ext_opts.num_threads = int(args.threads)
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
        )
    else:
        sift_opts = pycolmap.SiftExtractionOptions()
        sift_opts.max_num_features = int(args.max_features)
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            camera_model="OPENCV",
            reader_options=reader_opts,
            sift_options=sift_opts,
        )
    if cam_params_raw:
        import struct

        vals = [float(x) for x in cam_params_raw.split(",") if x.strip()]
        if vals:
            conn_cam = sqlite3.connect(str(db_path))
            conn_cam.execute("UPDATE cameras SET params = ?", (struct.pack(f"<{len(vals)}d", *vals),))
            conn_cam.commit()
            conn_cam.close()
            print(f"[sfm] initialized camera params ({len(vals)} floats): {vals}", flush=True)
    print(f"[sfm] feature extraction done in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    _build_vlad_pairs(
        db_path,
        pairs_path,
        seq_overlap=int(args.seq_overlap),
        top_k=int(args.vlad_topk),
        ref_top_k=int(args.ref_topk),
    )

    if hasattr(pycolmap, "match_image_pairs"):
        match_opts = pycolmap.FeatureMatchingOptions()
        if hasattr(match_opts, "num_threads"):
            match_opts.num_threads = int(args.threads)
        pair_opts = pycolmap.ImportedPairingOptions()
        pair_opts.match_list_path = str(pairs_path)
        pycolmap.match_image_pairs(
            database_path=str(db_path),
            matching_options=match_opts,
            pairing_options=pair_opts,
        )
    elif hasattr(pycolmap, "FeatureMatchingOptions"):
        match_opts = pycolmap.FeatureMatchingOptions()
        if hasattr(match_opts, "num_threads"):
            match_opts.num_threads = int(args.threads)
        pair_opts = pycolmap.PairedMatchingOptions()
        pair_opts.match_list_path = str(pairs_path)
        pycolmap.match_pairs(
            database_path=str(db_path),
            matching_options=match_opts,
            pair_options=pair_opts,
        )
    else:
        sift_m = pycolmap.SiftMatchingOptions()
        pair_opts = pycolmap.PairedMatchingOptions()
        pair_opts.match_list_path = str(pairs_path)
        pycolmap.match_pairs(
            database_path=str(db_path),
            sift_options=sift_m,
            pair_options=pair_opts,
        )
    print(f"[sfm] feature matching done in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    pipe_opts = pycolmap.IncrementalPipelineOptions()
    pipe_opts.num_threads = int(args.threads)
    pipe_opts.min_num_matches = 15
    pipe_opts.multiple_models = True
    pipe_opts.max_num_models = 8
    pipe_opts.ba_global_max_num_iterations = 50
    if getattr(args, "lock_intrinsics", False):
        if hasattr(pipe_opts, "ba_refine_focal_length"):
            pipe_opts.ba_refine_focal_length = False
        if hasattr(pipe_opts, "ba_refine_principal_point"):
            pipe_opts.ba_refine_principal_point = False
        if hasattr(pipe_opts, "ba_refine_extra_params"):
            pipe_opts.ba_refine_extra_params = False
        print("[sfm] locked camera intrinsics during BA", flush=True)
    abs_min_inl = int(getattr(args, "abs_pose_min_inliers", 0) or 0)
    if abs_min_inl > 0:
        if hasattr(pipe_opts, "mapper") and hasattr(pipe_opts.mapper, "abs_pose_min_num_inliers"):
            pipe_opts.mapper.abs_pose_min_num_inliers = abs_min_inl
        elif hasattr(pipe_opts, "abs_pose_min_num_inliers"):
            pipe_opts.abs_pose_min_num_inliers = abs_min_inl
        print(f"[sfm] set abs_pose_min_num_inliers={abs_min_inl}", flush=True)
    maps = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(img_dir),
        output_path=str(sparse_dir),
        options=pipe_opts,
    )
    print(f"[sfm] incremental mapping done in {time.time() - t2:.1f}s -> {len(maps)} model(s)", flush=True)
    _summarize_reconstructions(maps, sfm_dir)
    return sparse_dir


# ----------------------------------------------------------------------------- stage 3: 3DGS / 2DGS training


def _ssim_loss(img1, img2):
    import torch.nn.functional as F

    # img1, img2: (1, 3, H, W)
    c1 = 0.01**2
    c2 = 0.03**2
    mu1 = F.avg_pool2d(img1, 11, 1, 5, count_include_pad=False)
    mu2 = F.avg_pool2d(img2, 11, 1, 5, count_include_pad=False)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = (F.avg_pool2d(img1 * img1, 11, 1, 5, count_include_pad=False) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.avg_pool2d(img2 * img2, 11, 1, 5, count_include_pad=False) - mu2_sq).clamp(min=0.0)
    sigma12 = F.avg_pool2d(img1 * img2, 11, 1, 5, count_include_pad=False) - mu1_mu2
    denom = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / denom.clamp(min=1e-6)
    return (1.0 - ssim_map.clamp(-1.0, 1.0)).mean()


def _rgb_to_sh(rgb):
    c0 = 0.28209479177387814
    return (rgb - 0.5) / c0


def _knn_dist2(pts_np: np.ndarray, k: int = 4) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(pts_np)
    dists, _ = tree.query(pts_np, k=min(k, len(pts_np)))
    if dists.ndim == 1:
        return np.full(len(pts_np), 0.05**2, dtype=np.float32)
    mean_d2 = np.mean(dists[:, 1:] ** 2, axis=1)
    return np.clip(mean_d2, 1e-6, 4.0).astype(np.float32)


def _save_ply(path: Path, means, quats, scales, opacities, sh0, shN=None):
    from plyfile import PlyData, PlyElement

    m = means.detach().cpu().numpy().astype(np.float32)
    q = quats.detach().cpu().numpy().astype(np.float32)
    s = scales.detach().cpu().numpy().astype(np.float32)
    op = opacities.detach().cpu().numpy().astype(np.float32).reshape(-1)
    dc = sh0.detach().cpu().numpy().astype(np.float32).reshape(-1, 3)

    dtype_list = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("f_dc_0", "f4"),
        ("f_dc_1", "f4"),
        ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"),
        ("scale_1", "f4"),
        ("scale_2", "f4"),
        ("rot_0", "f4"),
        ("rot_1", "f4"),
        ("rot_2", "f4"),
        ("rot_3", "f4"),
    ]
    n = len(m)
    verts = np.empty(n, dtype=dtype_list)
    verts["x"], verts["y"], verts["z"] = m[:, 0], m[:, 1], m[:, 2]
    verts["nx"], verts["ny"], verts["nz"] = 0.0, 0.0, 0.0
    verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"] = dc[:, 0], dc[:, 1], dc[:, 2]
    verts["opacity"] = op
    verts["scale_0"], verts["scale_1"], verts["scale_2"] = s[:, 0], s[:, 1], s[:, 2]
    verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"] = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    PlyData([PlyElement.describe(verts, "vertex")]).write(str(path))


def stage_train(args: argparse.Namespace) -> Path:
    import cv2
    import gsplat
    import pycolmap
    import torch
    import torch.nn.functional as F

    work = Path(args.work_dir).resolve()
    sfm_dir = work / "sfm"
    summary_path = sfm_dir / "sfm_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_id = int(args.model_id) if args.model_id >= 0 else int(summary[0]["model_id"])

    sparse_model = sfm_dir / "sparse" / str(model_id)
    undist_dir = work / f"undistorted_m{model_id}"
    if not (undist_dir / "sparse").exists() or not args.reuse_undist:
        if undist_dir.exists():
            shutil.rmtree(undist_dir)
        undist_dir.mkdir(parents=True, exist_ok=True)
        print(f"[train] undistorting COLMAP model {model_id}...", flush=True)
        pycolmap.undistort_images(
            output_path=str(undist_dir),
            input_path=str(sparse_model),
            image_path=str(work / "images"),
        )

    rec = pycolmap.Reconstruction(str(undist_dir / "sparse"))
    gs_dir = work / f"gs_m{model_id}"
    gs_dir.mkdir(parents=True, exist_ok=True)

    # Load images + poses into CPU RAM (downscaled if --train-scale < 1)
    scale = float(args.train_scale)
    imgs_t = []
    viewmats = []
    Ks = []
    img_names = []
    cam_centers = []

    for im_id, im in sorted(rec.images.items()):
        p = undist_dir / "images" / im.name
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cam = rec.cameras[im.camera_id]
        h0, w0 = rgb.shape[:2]
        w1, h1 = int(round(w0 * scale)), int(round(h0 * scale))
        if (w1, h1) != (w0, h0):
            rgb = cv2.resize(rgb, (w1, h1), interpolation=cv2.INTER_AREA)
        sx, sy = w1 / float(w0), h1 / float(h0)
        K_mat = cam.calibration_matrix().astype(np.float32)
        K_mat[0, 0] *= sx
        K_mat[0, 2] *= sx
        K_mat[1, 1] *= sy
        K_mat[1, 2] *= sy

        c2w_mat = _c2w_mat(im)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :4] = _cam_from_world_mat(im).astype(np.float32)
        cam_centers.append(c2w_mat[:3, 3].astype(np.float32))

        imgs_t.append(torch.from_numpy(rgb).float() / 255.0)
        viewmats.append(torch.from_numpy(w2c))
        Ks.append(torch.from_numpy(K_mat))
        img_names.append(im.name)

    n_views = len(imgs_t)
    cam_centers_np = np.stack(cam_centers, axis=0)
    cam_radius = float(np.median(np.linalg.norm(cam_centers_np - cam_centers_np.mean(axis=0), axis=1)))
    scene_scale = float(np.clip(cam_radius, 1.0, 6.0))
    print(
        f"[train] loaded {n_views} views ({imgs_t[0].shape[1]}x{imgs_t[0].shape[0]}), "
        f"scene_scale={scene_scale:.2f} (cam_radius={cam_radius:.2f}), mode={args.mode}, steps={args.steps}",
        flush=True,
    )

    # Initialize Gaussians from COLMAP 3D points
    pts3d = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)
    cols3d = np.array([p.color for p in rec.points3D.values()], dtype=np.float32) / 255.0
    if len(pts3d) == 0:
        raise RuntimeError("COLMAP reconstruction has 0 3D points")

    dist2 = _knn_dist2(pts3d, k=4)
    init_rad = np.clip(np.sqrt(dist2), 1e-3, 0.12)
    init_scales = np.log(init_rad)[:, None].repeat(3, axis=1)
    n_pts = len(pts3d)

    device = torch.device("cuda")
    means = torch.nn.Parameter(torch.from_numpy(pts3d).to(device))
    scales = torch.nn.Parameter(torch.from_numpy(init_scales).to(device))
    quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(n_pts, 1))
    opacities = torch.nn.Parameter(torch.logit(torch.full((n_pts,), 0.25, device=device)))
    sh0 = torch.nn.Parameter(_rgb_to_sh(torch.from_numpy(cols3d).to(device)).unsqueeze(1))
    sh_degree = int(args.sh_degree)
    sh_rest_n = (sh_degree + 1) ** 2 - 1
    shN = torch.nn.Parameter(torch.zeros((n_pts, sh_rest_n, 3), device=device))

    params = torch.nn.ParameterDict(
        dict(means=means, scales=scales, quats=quats, opacities=opacities, sh0=sh0, shN=shN)
    )
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {k: torch.optim.Adam([{"params": [params[k]], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}

    strategy = gsplat.MCMCStrategy(
        cap_max=600_000,
        noise_lr=1e5,
        refine_start_iter=1000,
        refine_stop_iter=int(args.steps * 0.72),
        refine_every=200,
        min_opacity=0.005,
        verbose=False,
    )
    strategy_state = strategy.initialize_state()

    t0 = time.time()
    rng = np.random.default_rng(123)
    steps = int(args.steps)
    use_2dgs = args.mode == "2dgs"
    eval_indices = np.linspace(0, n_views - 1, min(12, n_views), dtype=int).tolist()

    for step in range(1, steps + 1):
        # Exponential LR decay for means
        frac = step / float(steps)
        lr_m = lrs["means"] * (0.01**frac)
        for pg in optimizers["means"].param_groups:
            pg["lr"] = lr_m

        idx = int(rng.integers(0, n_views))
        gt = imgs_t[idx].to(device, non_blocking=True)
        vm = viewmats[idx].unsqueeze(0).to(device, non_blocking=True)
        K_t = Ks[idx].unsqueeze(0).to(device, non_blocking=True)
        H, W = gt.shape[:2]

        sh_deg_cur = min(sh_degree, step // 1000)
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        q_norm = F.normalize(params["quats"], dim=-1)
        sc = torch.exp(params["scales"].clamp(-10.0, 0.2))
        op = torch.sigmoid(params["opacities"])

        if use_2dgs:
            renders, alphas, normals, normals_from_depth, render_distort, render_median, info = (
                gsplat.rasterization_2dgs(
                    means=params["means"],
                    quats=q_norm,
                    scales=sc,
                    opacities=op,
                    colors=colors,
                    viewmats=vm,
                    Ks=K_t,
                    width=W,
                    height=H,
                    sh_degree=sh_deg_cur,
                    render_mode="RGB+ED",
                    packed=False,
                )
            )
            rgb_pred = renders[0, ..., :3]
        else:
            renders, alphas, info = gsplat.rasterization(
                means=params["means"],
                quats=q_norm,
                scales=sc,
                opacities=op,
                colors=colors,
                viewmats=vm,
                Ks=K_t,
                width=W,
                height=H,
                sh_degree=sh_deg_cur,
                render_mode="RGB",
                packed=False,
            )
            rgb_pred = renders[0]

        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)

        rgb_clamped = rgb_pred.clamp(0.0, 1.0)
        l1 = F.l1_loss(rgb_clamped, gt)
        mse = F.mse_loss(rgb_clamped, gt)
        loss = 0.85 * l1 + 0.15 * mse
        if use_2dgs:
            nc_loss = (1.0 - (normals[0] * normals_from_depth[0]).sum(dim=-1)).mean()
            loss = loss + 0.05 * nc_loss + 0.01 * render_distort.mean()

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        strategy.step_post_backward(
            params=params, optimizers=optimizers, state=strategy_state, step=step, info=info, lr=lr_m
        )

        if step in (500, 1000) or step % 3000 == 0 or step == steps:
            with torch.no_grad():
                colors_ev = torch.cat([params["sh0"], params["shN"]], dim=1)
                q_ev = F.normalize(params["quats"], dim=-1)
                sc_ev = torch.exp(params["scales"].clamp(-10.0, 0.2))
                op_ev = torch.sigmoid(params["opacities"])
                psnrs = []
                for j in eval_indices:
                    gt_j = imgs_t[j].to(device)
                    if use_2dgs:
                        r_j, _, _, _, _, _, _ = gsplat.rasterization_2dgs(
                            means=params["means"],
                            quats=q_ev,
                            scales=sc_ev,
                            opacities=op_ev,
                            colors=colors_ev,
                            viewmats=viewmats[j].unsqueeze(0).to(device),
                            Ks=Ks[j].unsqueeze(0).to(device),
                            width=gt_j.shape[1],
                            height=gt_j.shape[0],
                            sh_degree=sh_deg_cur,
                            render_mode="RGB",
                            packed=False,
                        )
                    else:
                        r_j, _, _ = gsplat.rasterization(
                            means=params["means"],
                            quats=q_ev,
                            scales=sc_ev,
                            opacities=op_ev,
                            colors=colors_ev,
                            viewmats=viewmats[j].unsqueeze(0).to(device),
                            Ks=Ks[j].unsqueeze(0).to(device),
                            width=gt_j.shape[1],
                            height=gt_j.shape[0],
                            sh_degree=sh_deg_cur,
                            render_mode="RGB",
                            packed=False,
                        )
                    mse_j = F.mse_loss(r_j[0].clamp(0.0, 1.0), gt_j).item()
                    psnrs.append(-10.0 * math.log10(max(mse_j, 1e-8)))
            print(
                f"  step {step:5d}/{steps} | loss={loss.item():.4f} | mean_psnr={np.mean(psnrs):.2f} dB "
                f"(min={np.min(psnrs):.1f}, max={np.max(psnrs):.1f}) | N={len(params['means']):,} | "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )

    ckpt_path = gs_dir / "gaussians.pt"
    torch.save(
        {
            "means": params["means"].detach().cpu(),
            "scales": params["scales"].detach().cpu(),
            "quats": params["quats"].detach().cpu(),
            "opacities": params["opacities"].detach().cpu(),
            "sh0": params["sh0"].detach().cpu(),
            "shN": params["shN"].detach().cpu(),
            "sh_degree": sh_degree,
            "mode": args.mode,
            "model_id": model_id,
            "scene_scale": scene_scale,
            "img_names": img_names,
        },
        ckpt_path,
    )
    ply_path = gs_dir / "gaussians.ply"
    _save_ply(ply_path, params["means"], params["quats"], params["scales"], params["opacities"], params["sh0"])
    print(f"[train] saved checkpoint -> {ckpt_path} and PLY -> {ply_path}", flush=True)
    return gs_dir


# ----------------------------------------------------------------------- stage 4: metric Sim(3) + BEV + mesh prior


def _fit_plane_ransac(
    pts: np.ndarray,
    n_iters: int = 800,
    thresh: float = 0.03,
    normal_prior: np.ndarray | None = None,
    min_cos: float = 0.85,
) -> tuple[np.ndarray, float, np.ndarray]:
    rng = np.random.default_rng(7)
    n = len(pts)
    best_inliers = np.zeros(n, dtype=bool)
    best_n = np.array([0.0, 0.0, 1.0]) if normal_prior is None else np.asarray(normal_prior, dtype=np.float64)
    best_d = 0.0
    for _ in range(n_iters):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        if normal_prior is not None and abs(float(np.dot(normal, normal_prior))) < min_cos:
            continue
        d = -float(np.dot(normal, p0))
        dist = np.abs(pts @ normal + d)
        inliers = dist < thresh
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_n = normal
            best_d = d
    # Refine with SVD on inliers
    inl = pts[best_inliers]
    if len(inl) >= 10:
        c = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        best_n = vt[-1]
        best_d = -float(np.dot(best_n, c))
    return best_n, best_d, best_inliers


def _estimate_gravity_and_manhattan(
    pts: np.ndarray,
    cam_centers: np.ndarray,
    cam_ups: np.ndarray,
    cam_height_m: float = 1.48,
    scale_override: float = 0.0,
) -> dict:
    """Compute Sim(3) transform (R, s, t) mapping COLMAP coords -> gravity-aligned Manhattan metric Z-up."""
    # 1) Rough gravity from average camera up vector (COLMAP camera +Y is down, so up = -R^T [0,1,0])
    up_mean = cam_ups.mean(axis=0)
    up_mean /= np.linalg.norm(up_mean) + 1e-9

    # Project points along up_mean to find lower floor candidates
    h_cam = cam_centers @ up_mean
    # Pick lowest 35% of cameras (1F cameras) for 1F floor estimation
    h_cam_1f = float(np.percentile(h_cam, 25))
    h_pts = pts @ up_mean
    # Floor points lie below 1F cameras (allow up to 1.5x trajectory span for compact rooms)
    span = float(np.linalg.norm(np.percentile(cam_centers, 95, axis=0) - np.percentile(cam_centers, 5, axis=0)))
    floor_mask = (h_pts < h_cam_1f - 0.02 * span) & (h_pts > h_cam_1f - 1.5 * span)
    floor_pts = pts[floor_mask]
    if len(floor_pts) > 8000:
        rng = np.random.default_rng(1)
        floor_pts = floor_pts[rng.choice(len(floor_pts), 8000, replace=False)]

    z_floor = None
    if len(floor_pts) >= 50:
        n_floor, d_floor, inl = _fit_plane_ransac(
            floor_pts,
            thresh=max(0.01, 0.005 * span),
            normal_prior=up_mean,
            min_cos=0.85,
        )
        if int(inl.sum()) >= 30:
            if np.dot(n_floor, up_mean) < 0:
                n_floor = -n_floor
                d_floor = -d_floor
            z_axis = n_floor / np.linalg.norm(n_floor)
            # Use the RANSAC floor plane intercept directly (avoid wall-point histogram bias)
            z_floor = float(-d_floor)
        else:
            z_axis = up_mean
    else:
        z_axis = up_mean

    # 2) Metric scale from 1F camera height above RANSAC floor plane
    z_cam = cam_centers @ z_axis
    z_pts = pts @ z_axis
    z_1f_cam = float(np.percentile(z_cam, 25))
    if z_floor is None or (z_1f_cam - z_floor) < 0.01 * span:
        low_z = z_pts[z_pts < z_1f_cam - 0.02 * span]
        z_floor = float(np.percentile(low_z, 15)) if len(low_z) > 100 else float(np.percentile(z_pts, 5))
    cam_h_raw = max(z_1f_cam - z_floor, 1e-3)
    scale = float(scale_override) if scale_override > 0 else float(cam_height_m / cam_h_raw)

    # 3) Manhattan XY yaw alignment from horizontal point gradients / wall slices
    # Build temporary Z-up basis
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    x0 = np.cross(ref, z_axis)
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(z_axis, x0)
    R0 = np.stack([x0, y0, z_axis], axis=0)

    pts_zup = (pts @ R0.T) * scale
    pts_zup[:, 2] -= z_floor * scale
    # Take wall slice z in [1.0, 2.8] m and find dominant wall orientation mod 90 deg
    wall = pts_zup[(pts_zup[:, 2] > 1.0) & (pts_zup[:, 2] < 2.8)]
    best_yaw = 0.0
    if len(wall) > 500:
        # Maximize kurtosis/peakedness of X and Y histograms across yaw in [0, 90) deg
        xy = wall[:, :2]
        if len(xy) > 20000:
            xy = xy[np.random.default_rng(2).choice(len(xy), 20000, replace=False)]
        best_score = -1.0
        for deg in np.linspace(0.0, 89.5, 180):
            rad = math.radians(deg)
            c, s = math.cos(rad), math.sin(rad)
            rx = xy[:, 0] * c - xy[:, 1] * s
            ry = xy[:, 0] * s + xy[:, 1] * c
            hx, _ = np.histogram(rx, bins=120)
            hy, _ = np.histogram(ry, bins=120)
            score = float(np.sum(hx.astype(np.float64) ** 2) + np.sum(hy.astype(np.float64) ** 2))
            if score > best_score:
                best_score = score
                best_yaw = float(deg)

    rad = math.radians(best_yaw)
    Rz = np.array([[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ R0

    # Center XY at median of camera centers, Z=0 at 1F floor
    cam_aligned = (cam_centers @ R.T) * scale
    t = np.array([-float(np.median(cam_aligned[:, 0])), -float(np.median(cam_aligned[:, 1])), -z_floor * scale])

    return dict(
        R=R.tolist(),
        scale=scale,
        t=t.tolist(),
        cam_height_m=cam_height_m,
        manhattan_yaw_deg=best_yaw,
    )


def _compute_adaptive_z_slices(
    cam_z: np.ndarray,
    cam_height_m: float = 1.48,
    multi_floor_thresh_m: float = 2.2,
) -> list[tuple[str, float, float]]:
    """Anchor BEV z-slices relative to each model's actual aligned floor(s).

    For single-floor models (whether 1F-only or 2F-only), the aligned floor is near z = 0
    (derived from median(cam_z) - cam_height_m), so slices are anchored to that floor rather
    than hardcoded upper-story elevations. Multi-floor models (where camera heights span >= 2.2 m)
    emit separate 1F and 2F slices anchored to each level's respective camera cluster.
    """
    cam_z = np.asarray(cam_z, dtype=np.float64).reshape(-1)
    if len(cam_z) == 0:
        z0 = 0.0
        return [
            ("bev_floor_full", round(z0 - 0.2, 3), round(z0 + 3.4, 3)),
            ("bev_floor_walls", round(z0 + 1.0, 3), round(z0 + 2.6, 3)),
            ("bev_floor_objects", round(z0 + 0.2, 3), round(z0 + 1.7, 3)),
        ]

    z_low = float(np.percentile(cam_z, 25))
    z_high = float(np.percentile(cam_z, 85))
    if (z_high - z_low) < multi_floor_thresh_m:
        z_floor = float(np.median(cam_z)) - cam_height_m
        return [
            ("bev_floor_full", round(z_floor - 0.2, 3), round(z_floor + 3.4, 3)),
            ("bev_floor_walls", round(z_floor + 1.0, 3), round(z_floor + 2.6, 3)),
            ("bev_floor_objects", round(z_floor + 0.2, 3), round(z_floor + 1.7, 3)),
        ]

    z_mid = 0.5 * (z_low + z_high)
    low_cluster = cam_z[cam_z < z_mid]
    high_cluster = cam_z[cam_z >= z_mid]
    z_f1 = (float(np.median(low_cluster)) if len(low_cluster) else z_low) - cam_height_m
    z_f2 = (float(np.median(high_cluster)) if len(high_cluster) else z_high) - cam_height_m
    z_1f_top = min(z_f1 + 3.6, max(z_f1 + 2.8, z_f2 - 0.2))
    return [
        ("bev_1f_full", round(z_f1 - 0.2, 3), round(z_1f_top, 3)),
        ("bev_1f_walls", round(z_f1 + 1.0, 3), round(z_f1 + 2.6, 3)),
        ("bev_1f_cars", round(z_f1 + 0.2, 3), round(z_f1 + 1.7, 3)),
        ("bev_2f_full", round(z_f2 - 0.2, 3), round(z_f2 + 3.4, 3)),
        ("bev_2f_walls", round(z_f2 + 1.0, 3), round(z_f2 + 2.6, 3)),
        ("bev_2f_objects", round(z_f2 + 0.2, 3), round(z_f2 + 1.7, 3)),
    ]


def _filter_gaussians_for_bev(
    means: np.ndarray,
    scales: np.ndarray,
    opacities: np.ndarray,
    bounds_xyz: tuple[float, float, float, float, float, float],
    max_scale: float = 0.25,
    min_opacity: float = 0.70,
) -> np.ndarray:
    """Return boolean mask keeping only sharp, opaque, in-bounds Gaussians for clean BEV rendering."""
    means = np.asarray(means, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    opacities = np.asarray(opacities, dtype=np.float64).reshape(-1)
    x0, x1, y0, y1, z0, z1 = bounds_xyz
    max_s = np.max(scales, axis=-1) if scales.ndim == 2 else scales
    return (
        (max_s < max_scale)
        & (opacities >= min_opacity)
        & (means[:, 0] >= x0)
        & (means[:, 0] <= x1)
        & (means[:, 1] >= y0)
        & (means[:, 1] <= y1)
        & (means[:, 2] >= z0)
        & (means[:, 2] <= z1)
    )


def _compute_tight_bounds(
    cams_al: np.ndarray,
    sfm_pts_al: np.ndarray | None = None,
    margin_xy: float = 5.5,
) -> tuple[float, float, float, float, float, float]:
    """Compute tight metric XY/Z bounds anchored to camera trajectory and sparse SfM points."""
    c_min = np.percentile(cams_al, 1, axis=0)
    c_max = np.percentile(cams_al, 99, axis=0)
    x0, x1 = float(c_min[0] - margin_xy), float(c_max[0] + margin_xy)
    y0, y1 = float(c_min[1] - margin_xy), float(c_max[1] + margin_xy)
    if sfm_pts_al is not None and len(sfm_pts_al) >= 50:
        p_min = np.percentile(sfm_pts_al, 2, axis=0)
        p_max = np.percentile(sfm_pts_al, 98, axis=0)
        # Keep within union of camera+margin and SfM core, clamped to at most camera+8m
        x0 = max(float(c_min[0] - 8.0), min(x0, float(p_min[0] - 1.5)))
        x1 = min(float(c_max[0] + 8.0), max(x1, float(p_max[0] + 1.5)))
        y0 = max(float(c_min[1] - 8.0), min(y0, float(p_min[1] - 1.5)))
        y1 = min(float(c_max[1] + 8.0), max(y1, float(p_max[1] + 1.5)))
    z_floor_min = float(np.percentile(cams_al[:, 2], 5)) - 2.0
    z_ceil_max = float(np.percentile(cams_al[:, 2], 95)) + 3.0
    return (
        float(math.floor(x0)),
        float(math.ceil(x1)),
        float(math.floor(y0)),
        float(math.ceil(y1)),
        float(math.floor(min(-0.5, z_floor_min))),
        float(math.ceil(max(4.5, z_ceil_max))),
    )


def _draw_camera_overlay(
    rgb: np.ndarray,
    bounds_xy: tuple[float, float, float, float],
    aligned_cams: dict,
    z_min: float | None = None,
    z_max: float | None = None,
) -> np.ndarray:
    """Draw camera trajectory (cyan dots) and labeled ref_* cameras with viewing arrows onto a BEV image."""
    import cv2

    img = rgb.copy()
    h, w = img.shape[:2]
    x0, x1, y0, y1 = bounds_xy
    span_x = max(x1 - x0, 1e-3)
    span_y = max(y1 - y0, 1e-3)

    def to_px(x: float, y: float) -> tuple[int, int]:
        u = int(round((x - x0) / span_x * w))
        v = int(round((y1 - y) / span_y * h))
        return u, v

    for nm, info in aligned_cams.items():
        ex, ey, ez = info["eye"]
        if z_min is not None and z_max is not None and not (z_min - 0.8 <= ez <= z_max + 0.8):
            continue
        u, v = to_px(ex, ey)
        if not (0 <= u < w and 0 <= v < h):
            continue
        if not nm.startswith("ref_"):
            cv2.circle(img, (u, v), 2, (80, 220, 255), -1)

    for nm, info in sorted(aligned_cams.items()):
        if not nm.startswith("ref_"):
            continue
        ex, ey, ez = info["eye"]
        if z_min is not None and z_max is not None and not (z_min - 0.8 <= ez <= z_max + 0.8):
            continue
        u, v = to_px(ex, ey)
        if not (0 <= u < w and 0 <= v < h):
            continue
        yaw = math.radians(float(info["yaw_deg"]))
        u2, v2 = to_px(ex + 1.8 * math.cos(yaw), ey + 1.8 * math.sin(yaw))
        cv2.arrowedLine(img, (u, v), (u2, v2), (255, 60, 60), 3, tipLength=0.28)
        cv2.circle(img, (u, v), 5, (255, 255, 0), -1)
        label = Path(nm).stem.replace("ref_", "")
        cv2.putText(img, label, (u + 7, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, label, (u + 7, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 80), 1)
    return img


def _render_dense_point_floorplan(
    pts: np.ndarray,
    cols: np.ndarray,
    z_min: float,
    z_max: float,
    bounds_xy: tuple[float, float, float, float],
    width: int = 1800,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize depth-fused dense points in [z_min, z_max] into sharp RGB and wall-density BEVs."""
    x0, x1, y0, y1 = bounds_xy
    span_x = max(x1 - x0, 1.0)
    span_y = max(y1 - y0, 1.0)
    height = max(256, int(round(width * span_y / span_x)))

    mask = (
        (pts[:, 2] >= z_min)
        & (pts[:, 2] <= z_max)
        & (pts[:, 0] >= x0)
        & (pts[:, 0] <= x1)
        & (pts[:, 1] >= y0)
        & (pts[:, 1] <= y1)
    )
    rgb_img = np.full((height, width, 3), 20, dtype=np.uint8)
    dens_img = np.full((height, width, 3), (18, 22, 34), dtype=np.uint8)
    if int(mask.sum()) < 10:
        return rgb_img, dens_img

    p = pts[mask]
    c = cols[mask]
    us = np.clip(((p[:, 0] - x0) / span_x * (width - 1)).astype(np.int32), 0, width - 1)
    vs = np.clip(((y1 - p[:, 1]) / span_y * (height - 1)).astype(np.int32), 0, height - 1)

    # Top-down RGB: sort ascending by z so higher surfaces overwrite floor
    order = np.argsort(p[:, 2])
    us_o, vs_o, c_o = us[order], vs[order], c[order]
    c_u8 = np.clip(c_o * 255.0, 0, 255).astype(np.uint8)
    rgb_img[vs_o, us_o] = c_u8

    # Wall/structure occupancy density map (log-scaled vertical point count per pixel)
    counts = np.zeros((height, width), dtype=np.float32)
    np.add.at(counts, (vs, us), 1.0)
    if counts.max() > 0:
        norm = np.log1p(counts) / np.log1p(float(np.percentile(counts[counts > 0], 98)))
        norm = np.clip(norm, 0.0, 1.0)
        # Map density to crisp high-contrast architectural palette (dark navy -> cyan -> white)
        r = np.clip((norm - 0.45) * 1.82 * 255.0, 18, 255).astype(np.uint8)
        g = np.clip(norm * 255.0, 22, 255).astype(np.uint8)
        b = np.clip(34 + norm * 221.0, 34, 255).astype(np.uint8)
        occupied = counts > 0
        dens_img[occupied, 0] = r[occupied]
        dens_img[occupied, 1] = g[occupied]
        dens_img[occupied, 2] = b[occupied]

    return rgb_img, dens_img


def _render_ortho_bev(
    means,
    quats,
    scales,
    opacities,
    colors,
    sh_degree: int,
    z_min: float,
    z_max: float,
    bounds_xy: tuple[float, float, float, float],
    width: int = 1600,
    axis: str = "z",
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Render an orthographic slice (top-down BEV or X-Z / Y-Z elevation) via distant telephoto camera."""
    import gsplat
    import torch

    device = means.device
    if axis == "z":
        mask = (means[:, 2] >= z_min) & (means[:, 2] <= z_max)
        x0, x1, y0, y1 = bounds_xy
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        span_x, span_y = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        height = max(256, int(round(width * span_y / span_x)))
        dist = 300.0
        # Camera at (cx, cy, z_max + dist) looking straight down (-Z):
        # cam_right = +X, cam_down = -Y (so image top is +Y north), cam_fwd = -Z
        R_w2c = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
        cam_pos = np.array([cx, cy, z_max + dist], dtype=np.float32)
    elif axis == "y":
        # Elevation looking +Y (X right, Z up): slice y in [z_min, z_max], bounds_xy = (x0, x1, z0, z1)
        mask = (means[:, 1] >= z_min) & (means[:, 1] <= z_max)
        x0, x1, y0, y1 = bounds_xy
        cx, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        span_x, span_y = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        height = max(256, int(round(width * span_y / span_x)))
        dist = 300.0
        # cam_right = +X, cam_down = -Z, cam_fwd = +Y
        R_w2c = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        cam_pos = np.array([cx, z_min - dist, cz], dtype=np.float32)
    else:
        # Elevation looking +X (Y right, Z up): slice x in [z_min, z_max], bounds_xy = (y0, y1, z0, z1)
        mask = (means[:, 0] >= z_min) & (means[:, 0] <= z_max)
        x0, x1, y0, y1 = bounds_xy
        cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        span_x, span_y = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        height = max(256, int(round(width * span_y / span_x)))
        dist = 300.0
        # cam_right = +Y, cam_down = -Z, cam_fwd = +X
        R_w2c = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        cam_pos = np.array([z_min - dist, cy, cz], dtype=np.float32)

    if int(mask.sum().item()) < 10:
        return np.zeros((height, width, 3), dtype=np.uint8), (x0, x1, y0, y1)

    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R_w2c
    w2c[:3, 3] = -R_w2c @ cam_pos
    fx = width * dist / span_x
    fy = height * dist / span_y
    K = np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)

    with torch.no_grad():
        renders, _, _ = gsplat.rasterization(
            means=means[mask],
            quats=quats[mask],
            scales=scales[mask],
            opacities=opacities[mask],
            colors=colors[mask],
            viewmats=torch.from_numpy(w2c).unsqueeze(0).to(device),
            Ks=torch.from_numpy(K).unsqueeze(0).to(device),
            width=width,
            height=height,
            sh_degree=sh_degree,
            render_mode="RGB",
            backgrounds=torch.full((1, 3), 0.08, device=device),
            packed=False,
        )
    rgb = (renders[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    return rgb, (x0, x1, y0, y1)


def _draw_metric_grid(
    rgb: np.ndarray, bounds: tuple[float, float, float, float], label_x="X", label_y="Y"
) -> np.ndarray:
    import cv2

    img = rgb.copy()
    h, w = img.shape[:2]
    x0, x1, y0, y1 = bounds

    def to_px(x: float, y: float) -> tuple[int, int]:
        u = int(round((x - x0) / (x1 - x0) * w))
        v = int(round((y1 - y) / (y1 - y0) * h))
        return u, v

    for x in range(int(math.floor(x0)), int(math.ceil(x1)) + 1):
        u, _ = to_px(x, y0)
        major = x % 5 == 0
        col = (255, 220, 60) if major else (120, 120, 120)
        cv2.line(img, (u, 0), (u, h - 1), col, 2 if major else 1)
        if major:
            cv2.putText(img, f"{label_x}={x}m", (u + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 80), 2)

    for y in range(int(math.floor(y0)), int(math.ceil(y1)) + 1):
        _, v = to_px(x0, y)
        major = y % 5 == 0
        col = (255, 220, 60) if major else (120, 120, 120)
        cv2.line(img, (0, v), (w - 1, v), col, 2 if major else 1)
        if major:
            cv2.putText(img, f"{label_y}={y}m", (8, max(20, v - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 80), 2)

    return img


def stage_prior(args: argparse.Namespace) -> Path:
    import cv2
    import gsplat
    from plyfile import PlyData, PlyElement
    import pycolmap
    import torch
    import torch.nn.functional as F
    import trimesh

    work = Path(args.work_dir).resolve()
    sfm_dir = work / "sfm"
    summary = json.loads((sfm_dir / "sfm_summary.json").read_text(encoding="utf-8"))
    model_id = int(args.model_id) if args.model_id >= 0 else int(summary[0]["model_id"])

    gs_dir = work / f"gs_m{model_id}"
    undist_dir = work / f"undistorted_m{model_id}"
    prior_dir = work / f"prior_m{model_id}"
    bev_dir = prior_dir / "bev"
    mesh_dir = prior_dir / "mesh"
    render_dir = prior_dir / "ref_renders"
    for d in (bev_dir, mesh_dir, render_dir):
        d.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(gs_dir / "gaussians.pt", map_location="cpu", weights_only=False)
    rec = pycolmap.Reconstruction(str(undist_dir / "sparse"))

    cam_centers = []
    cam_ups = []
    cam_records = {}
    for _, im in sorted(rec.images.items()):
        c2w = _c2w_mat(im)
        cam_centers.append(c2w[:3, 3])
        cam_ups.append(-c2w[:3, 1])  # COLMAP +Y is down
        cam = rec.cameras[im.camera_id]
        cam_records[im.name] = dict(
            c2w=c2w.tolist(),
            width=int(cam.width),
            height=int(cam.height),
            K=cam.calibration_matrix().tolist(),
        )
    cam_centers_np = np.array(cam_centers, dtype=np.float64)
    cam_ups_np = np.array(cam_ups, dtype=np.float64)

    # Filter opaque Gaussians for gravity/floor/Manhattan estimation
    op_raw = torch.sigmoid(ckpt["opacities"]).numpy()
    means_raw = ckpt["means"].numpy().astype(np.float64)
    opaque_pts = means_raw[op_raw > 0.5]
    if len(opaque_pts) < 1000:
        opaque_pts = means_raw

    sim3 = _estimate_gravity_and_manhattan(
        opaque_pts,
        cam_centers_np,
        cam_ups_np,
        cam_height_m=float(args.cam_height),
        scale_override=float(args.scale_override),
    )
    R = np.array(sim3["R"], dtype=np.float64)
    s = float(sim3["scale"])
    t = np.array(sim3["t"], dtype=np.float64)

    # Transform Gaussians into aligned metric Z-up frame
    device = torch.device("cuda")
    R_t = torch.from_numpy(R.astype(np.float32)).to(device)
    t_t = torch.from_numpy(t.astype(np.float32)).to(device)

    means_al = (ckpt["means"].to(device) @ R_t.T) * s + t_t
    scales_al = torch.exp(ckpt["scales"].to(device).clamp(-10.0, 0.2)) * s
    # Rotate Gaussian quaternions by R (convert R to wxyz quat)
    from scipy.spatial.transform import Rotation

    q_xyzw = Rotation.from_matrix(R).as_quat()
    q_R = torch.tensor([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], device=device, dtype=torch.float32)
    q_src = F.normalize(ckpt["quats"].to(device), dim=-1)
    # Quaternion multiply q_R * q_src
    w1, x1, y1, z1 = q_R
    w2, x2, y2, z2 = q_src.unbind(dim=-1)
    quats_al = torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
    opacities_al = torch.sigmoid(ckpt["opacities"].to(device))
    colors_al = torch.cat([ckpt["sh0"], ckpt["shN"]], dim=1).to(device)
    sh_degree = int(ckpt["sh_degree"])

    # Compute tight scene XY/Z bounds anchored to camera trajectory + sparse SfM points
    cams_al = (cam_centers_np @ R.T) * s + t
    sfm_pts_raw = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    sfm_pts_al = (sfm_pts_raw @ R.T) * s + t if len(sfm_pts_raw) else None
    x0, x1, y0, y1, z0, z1 = _compute_tight_bounds(cams_al, sfm_pts_al=sfm_pts_al, margin_xy=5.5)
    z_slices = _compute_adaptive_z_slices(cams_al[:, 2], cam_height_m=float(args.cam_height))
    print(
        f"[prior] aligned metric bounds: X=[{x0}, {x1}] ({x1 - x0:.1f}m), "
        f"Y=[{y0}, {y1}] ({y1 - y0:.1f}m), Z=[{z0}, {z1}] ({z1 - z0:.1f}m), scale={s:.4f}",
        flush=True,
    )
    print(f"[prior] adaptive z-slices: {z_slices}", flush=True)

    # Filter floating / oversized / out-of-bounds Gaussians for crisp orthographic BEV rendering
    bev_mask_np = _filter_gaussians_for_bev(
        means_al.detach().cpu().numpy(),
        scales_al.detach().cpu().numpy(),
        opacities_al.detach().cpu().numpy(),
        bounds_xyz=(x0, x1, y0, y1, z0, z1),
        max_scale=float(args.bev_max_scale),
        min_opacity=float(args.bev_min_opacity),
    )
    if int(bev_mask_np.sum()) < 500:
        n_kept = int(bev_mask_np.sum())
        print(
            f"[prior] warning: strict BEV filter left only {n_kept} Gaussians; relaxing to opacity>=0.4",
            flush=True,
        )
        bev_mask_np = _filter_gaussians_for_bev(
            means_al.detach().cpu().numpy(),
            scales_al.detach().cpu().numpy(),
            opacities_al.detach().cpu().numpy(),
            bounds_xyz=(x0, x1, y0, y1, z0, z1),
            max_scale=max(0.5, float(args.bev_max_scale) * 2.0),
            min_opacity=0.40,
        )
    bev_mask = torch.from_numpy(bev_mask_np).to(device)
    print(
        f"[prior] BEV Gaussian filter: kept {int(bev_mask_np.sum()):,}/{len(bev_mask_np):,} "
        f"({100.0 * bev_mask_np.mean():.1f}%, max_scale<{args.bev_max_scale}m, op>={args.bev_min_opacity})",
        flush=True,
    )

    # Export aligned cameras + render 3DGS views for all registered ref_* frames
    aligned_cams = {}
    ref_psnrs = {}
    for name, rec_c in cam_records.items():
        c2w_raw = np.array(rec_c["c2w"], dtype=np.float64)
        R_c2w = R @ c2w_raw[:3, :3]
        pos_al = (R @ c2w_raw[:3, 3]) * s + t
        c2w_al = np.eye(4, dtype=np.float64)
        c2w_al[:3, :3] = R_c2w
        c2w_al[:3, 3] = pos_al
        # In COLMAP convention, cam forward = +Z, cam right = +X, cam down = +Y
        fwd = R_c2w[:, 2]
        yaw_deg = math.degrees(math.atan2(fwd[1], fwd[0]))
        pitch_deg = math.degrees(math.asin(np.clip(fwd[2], -1.0, 1.0)))
        K = np.array(rec_c["K"], dtype=np.float64)
        hfov_deg = math.degrees(2.0 * math.atan(rec_c["width"] / (2.0 * K[0, 0])))
        aligned_cams[name] = dict(
            eye=[round(float(v), 4) for v in pos_al],
            c2w=c2w_al.tolist(),
            K=K.tolist(),
            width=rec_c["width"],
            height=rec_c["height"],
            hfov_deg=round(hfov_deg, 3),
            yaw_deg=round(yaw_deg, 2),
            pitch_deg=round(pitch_deg, 2),
        )
        if name.startswith("ref_"):
            w2c_al = np.linalg.inv(c2w_al).astype(np.float32)
            with torch.no_grad():
                r_out, _, _ = gsplat.rasterization(
                    means=means_al,
                    quats=quats_al,
                    scales=scales_al,
                    opacities=opacities_al,
                    colors=colors_al,
                    viewmats=torch.from_numpy(w2c_al).unsqueeze(0).to(device),
                    Ks=torch.from_numpy(K.astype(np.float32)).unsqueeze(0).to(device),
                    width=rec_c["width"],
                    height=rec_c["height"],
                    sh_degree=sh_degree,
                    render_mode="RGB",
                    packed=False,
                )
            pred_rgb = (r_out[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            gt_p = undist_dir / "images" / name
            if gt_p.exists():
                gt_rgb = cv2.cvtColor(cv2.imread(str(gt_p)), cv2.COLOR_BGR2RGB)
                mse = float(np.mean(((pred_rgb.astype(np.float32) - gt_rgb.astype(np.float32)) / 255.0) ** 2))
                psnr = -10.0 * math.log10(max(mse, 1e-8))
                ref_psnrs[name] = round(psnr, 2)
                panel = np.concatenate([gt_rgb, pred_rgb], axis=1)
                cv2.imwrite(str(render_dir / f"gs_{name}"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    # Depth-fused dense surface point cloud + marching-cubes mesh prior
    print("[prior] fusing expected-depth maps from training views into dense point cloud & mesh...", flush=True)
    all_pts = []
    all_cols = []
    cam_keys = sorted(aligned_cams.keys())
    step_v = max(1, len(cam_keys) // 160)
    for nm in cam_keys[::step_v]:
        info = aligned_cams[nm]
        w_d, h_d = max(1, info["width"] // 4), max(1, info["height"] // 4)
        K_d = np.array(info["K"], dtype=np.float32)
        K_d[0] *= w_d / float(info["width"])
        K_d[1] *= h_d / float(info["height"])
        c2w_d = np.array(info["c2w"], dtype=np.float32)
        w2c_d = np.linalg.inv(c2w_d).astype(np.float32)
        with torch.no_grad():
            r_out, alphas, _ = gsplat.rasterization(
                means=means_al,
                quats=quats_al,
                scales=scales_al,
                opacities=opacities_al,
                colors=colors_al,
                viewmats=torch.from_numpy(w2c_d).unsqueeze(0).to(device),
                Ks=torch.from_numpy(K_d).unsqueeze(0).to(device),
                width=w_d,
                height=h_d,
                sh_degree=sh_degree,
                render_mode="RGB+ED",
                packed=False,
            )
        rgb_d = r_out[0, ..., :3].clamp(0.0, 1.0).cpu().numpy()
        dep_d = r_out[0, ..., 3].cpu().numpy()
        alp_d = alphas[0, ..., 0].cpu().numpy()
        valid = (alp_d > 0.85) & (dep_d > 0.3) & (dep_d < 18.0)
        ys, xs = np.nonzero(valid)
        if len(xs) < 100:
            continue
        z = dep_d[ys, xs]
        x = (xs - K_d[0, 2]) * z / K_d[0, 0]
        y = (ys - K_d[1, 2]) * z / K_d[1, 1]
        p_cam = np.stack([x, y, z], axis=1)
        p_w = p_cam @ c2w_d[:3, :3].T + c2w_d[:3, 3]
        all_pts.append(p_w.astype(np.float32))
        all_cols.append(rgb_d[ys, xs].astype(np.float32))

    pts_vox = np.zeros((0, 3), dtype=np.float64)
    cols_vox = np.zeros((0, 3), dtype=np.float64)
    if all_pts:
        pts_cat = np.concatenate(all_pts, axis=0)
        cols_cat = np.concatenate(all_cols, axis=0)
        # Fast NumPy voxel downsampling (4 cm voxels) + mean color aggregation
        vox_size = 0.04
        vox_keys = np.floor(pts_cat / vox_size).astype(np.int32)
        _, inv, counts = np.unique(vox_keys, axis=0, return_inverse=True, return_counts=True)
        n_vox = len(counts)
        pts_vox = np.zeros((n_vox, 3), dtype=np.float64)
        cols_vox = np.zeros((n_vox, 3), dtype=np.float64)
        np.add.at(pts_vox, inv, pts_cat)
        np.add.at(cols_vox, inv, cols_cat)
        pts_vox /= counts[:, None]
        cols_vox /= counts[:, None]
        # Keep voxels observed >= 2 times to suppress stray depth floaters
        keep = counts >= 2
        if int(keep.sum()) >= 500:
            pts_vox = pts_vox[keep]
            cols_vox = cols_vox[keep]
        rgb_u8 = np.clip(cols_vox * 255.0, 0, 255).astype(np.uint8)
        verts = np.empty(
            len(pts_vox),
            dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
        )
        verts["x"], verts["y"], verts["z"] = pts_vox[:, 0], pts_vox[:, 1], pts_vox[:, 2]
        verts["red"], verts["green"], verts["blue"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
        dense_ply = mesh_dir / "dense_points.ply"
        PlyData([PlyElement.describe(verts, "vertex")]).write(str(dense_ply))
        print(f"  -> dense_points.ply: {len(pts_vox):,} points", flush=True)

        # Export lightweight voxelized architectural surface mesh via trimesh (12 cm pitch)
        try:
            mesh = trimesh.voxel.ops.points_to_marching_cubes(pts_vox, pitch=0.12)
            surf_ply = mesh_dir / "surface_mesh.ply"
            mesh.export(str(surf_ply))
            print(f"  -> surface_mesh.ply: {len(mesh.faces):,} triangles", flush=True)
        except Exception as e:
            print(f"  -> surface_mesh.ply skipped ({e}); dense_points.ply is ready", flush=True)

    # Render adaptive filtered 3DGS BEVs + sharp depth-fused dense-point floorplans with camera overlays
    means_f = means_al[bev_mask]
    quats_f = quats_al[bev_mask]
    scales_f = scales_al[bev_mask]
    opacities_f = opacities_al[bev_mask]
    colors_f = colors_al[bev_mask]

    slices = [(nm, "z", z_lo, z_hi, (x0, x1, y0, y1), "X", "Y") for nm, z_lo, z_hi in z_slices] + [
        ("section_xz", "y", y0, y1, (x0, x1, z0, z1), "X", "Z"),
        ("section_yz", "x", x0, x1, (y0, y1, z0, z1), "Y", "Z"),
    ]
    for name, axis, smin, smax, bnds, lx, ly in slices:
        rgb, b_out = _render_ortho_bev(
            means_f, quats_f, scales_f, opacities_f, colors_f, sh_degree, smin, smax, bnds, width=1800, axis=axis
        )
        cv2.imwrite(str(bev_dir / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        grid = _draw_metric_grid(rgb, b_out, label_x=lx, label_y=ly)
        if axis == "z":
            grid = _draw_camera_overlay(grid, b_out, aligned_cams, z_min=smin, z_max=smax)
        cv2.imwrite(str(bev_dir / f"{name}_grid.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"  -> rendered {name} [{smin:.2f}, {smax:.2f}] ({rgb.shape[1]}x{rgb.shape[0]})", flush=True)

        if axis == "z" and len(pts_vox) >= 100:
            fp_rgb, fp_dens = _render_dense_point_floorplan(pts_vox, cols_vox, smin, smax, bnds, width=1800)
            fp_rgb_grid = _draw_camera_overlay(
                _draw_metric_grid(fp_rgb, bnds, label_x="X", label_y="Y"), bnds, aligned_cams, z_min=smin, z_max=smax
            )
            fp_dens_grid = _draw_camera_overlay(
                _draw_metric_grid(fp_dens, bnds, label_x="X", label_y="Y"), bnds, aligned_cams, z_min=smin, z_max=smax
            )
            cv2.imwrite(str(bev_dir / f"dense_{name}_rgb_grid.png"), cv2.cvtColor(fp_rgb_grid, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(bev_dir / f"dense_{name}_density_grid.png"), cv2.cvtColor(fp_dens_grid, cv2.COLOR_RGB2BGR))

    # Save summary + aligned cameras
    meta = dict(
        model_id=model_id,
        sim3=sim3,
        bounds_m=dict(x=[x0, x1], y=[y0, y1], z=[z0, z1]),
        z_slices=[dict(name=nm, z_min=z_lo, z_max=z_hi) for nm, z_lo, z_hi in z_slices],
        bev_filter=dict(
            max_scale_m=float(args.bev_max_scale),
            min_opacity=float(args.bev_min_opacity),
            kept=int(bev_mask_np.sum()),
            total=len(bev_mask_np),
        ),
        num_cameras=len(aligned_cams),
        num_ref_cameras=len(ref_psnrs),
        ref_psnrs=ref_psnrs,
        mean_ref_psnr=round(float(np.mean(list(ref_psnrs.values()))), 2) if ref_psnrs else None,
    )
    (prior_dir / "prior_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (prior_dir / "cameras_aligned.json").write_text(json.dumps(aligned_cams, indent=2), encoding="utf-8")
    print(f"[prior] complete -> {prior_dir} (mean ref PSNR={meta['mean_ref_psnr']} dB)", flush=True)
    return prior_dir


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser):
        sp.add_argument("--work-dir", required=True, help="Working directory (use $OFW_JOB_DIR/... on 5090)")
        sp.add_argument("--model-id", type=int, default=-1, help="COLMAP sparse model id (-1 = largest)")

    for name in ("extract", "all"):
        sp = sub.add_parser(name)
        add_common(sp)
        sp.add_argument("--videos", required=True, help="Glob pattern for input videos")
        sp.add_argument("--reference-dir", default="", help="Optional directory of exact reference JPGs to inject")
        sp.add_argument("--size", default="1600x900", help="Extracted frame WxH")
        sp.add_argument("--fps", type=float, default=0.75, help="Default extraction fps for long clips")
        sp.add_argument("--short-clip-sec", type=float, default=65.0, help="Threshold for dense transition clips")
        sp.add_argument("--short-clip-fps", type=float, default=2.0, help="Extraction fps for short/transition clips")
        sp.add_argument("--clip-fps", default="", help="Per-clip fps overrides e.g. '0003=1.0,0004=2.5'")
        sp.add_argument(
            "--clip-windows",
            default="",
            help="Time windows per clip e.g. '0001:0-235@1.1:10,0004:0-8.5@10:4.0'",
        )
        sp.add_argument("--refs", default="", help="Comma-separated reference photo stems to inject")
        sp.add_argument("--min-sharpness", type=float, default=15.0, help="Min Laplacian variance to keep a frame")
        if name == "all":
            sp.add_argument("--max-features", type=int, default=4096)
            sp.add_argument("--seq-overlap", type=int, default=20)
            sp.add_argument("--vlad-topk", type=int, default=35)
            sp.add_argument("--ref-topk", type=int, default=80)
            sp.add_argument("--threads", type=int, default=28)
            sp.add_argument("--camera-params", default="", help="Initial comma-separated OPENCV camera params")
            sp.add_argument("--lock-intrinsics", action="store_true", help="Lock focal/principal/distortion in BA")
            sp.add_argument("--abs-pose-min-inliers", type=int, default=0, help="Override mapper abs_pose_min_inliers")
            sp.add_argument("--reuse-sfm", action="store_true")
            sp.add_argument("--steps", type=int, default=20000)
            sp.add_argument("--mode", choices=("3dgs", "2dgs"), default="3dgs")
            sp.add_argument("--sh-degree", type=int, default=3)
            sp.add_argument(
                "--train-scale", type=float, default=0.5, help="Image scale for 3DGS training (0.5=800x450)"
            )
            sp.add_argument("--reuse-undist", action="store_true")
            sp.add_argument("--cam-height", type=float, default=1.48)
            sp.add_argument("--scale-override", type=float, default=0.0)
            sp.add_argument("--bev-max-scale", type=float, default=0.25)
            sp.add_argument("--bev-min-opacity", type=float, default=0.70)

    sp_sfm = sub.add_parser("sfm")
    add_common(sp_sfm)
    sp_sfm.add_argument("--max-features", type=int, default=4096)
    sp_sfm.add_argument("--seq-overlap", type=int, default=20)
    sp_sfm.add_argument("--vlad-topk", type=int, default=35)
    sp_sfm.add_argument("--ref-topk", type=int, default=80)
    sp_sfm.add_argument("--threads", type=int, default=28)
    sp_sfm.add_argument("--camera-params", default="", help="Initial comma-separated OPENCV camera params")
    sp_sfm.add_argument("--lock-intrinsics", action="store_true", help="Lock focal/principal/distortion in BA")
    sp_sfm.add_argument("--abs-pose-min-inliers", type=int, default=0, help="Override mapper abs_pose_min_inliers")
    sp_sfm.add_argument("--reuse-sfm", action="store_true")

    sp_tr = sub.add_parser("train")
    add_common(sp_tr)
    sp_tr.add_argument("--steps", type=int, default=20000)
    sp_tr.add_argument("--mode", choices=("3dgs", "2dgs"), default="3dgs")
    sp_tr.add_argument("--sh-degree", type=int, default=3)
    sp_tr.add_argument("--train-scale", type=float, default=0.5)
    sp_tr.add_argument("--reuse-undist", action="store_true")

    sp_pr = sub.add_parser("prior")
    add_common(sp_pr)
    sp_pr.add_argument("--cam-height", type=float, default=1.48)
    sp_pr.add_argument("--scale-override", type=float, default=0.0)
    sp_pr.add_argument("--bev-max-scale", type=float, default=0.25)
    sp_pr.add_argument("--bev-min-opacity", type=float, default=0.70)

    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "extract":
        stage_extract(args)
    elif args.cmd == "sfm":
        stage_sfm(args)
    elif args.cmd == "train":
        stage_train(args)
    elif args.cmd == "prior":
        stage_prior(args)
    elif args.cmd == "all":
        stage_extract(args)
        stage_sfm(args)
        stage_train(args)
        stage_prior(args)


if __name__ == "__main__":
    main()
