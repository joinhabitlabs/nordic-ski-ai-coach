"""Nordic Ski AI Coach v0.2 — multi-technique, multi-view prototype."""
from __future__ import annotations

import os
import tempfile
from collections import defaultdict

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import interp1d

st.set_page_config(page_title="Nordic Ski AI Coach", page_icon="🎿", layout="wide")
st.title("🎿 Nordic Ski AI Coach")
st.caption("Version 0.2 · Skate + classic · Multiple clips and camera perspectives")

POSE = mp.solutions.pose
L = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24, "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28, "left_heel": 29, "right_heel": 30,
    "left_foot": 31, "right_foot": 32,
}
ANGLE_FEATURES = [
    "left_knee_flexion", "right_knee_flexion", "left_hip_angle", "right_hip_angle",
    "left_elbow_angle", "right_elbow_angle", "trunk_lean_proxy",
    "shoulder_tilt_proxy", "hip_tilt_proxy", "stance_width_proxy",
    "left_arm_reach", "right_arm_reach", "left_leg_extension", "right_leg_extension",
]
SKELETON_EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
                  (23,24),(23,25),(25,27),(24,26),(26,28)]


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1, 1))))


def vector_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / denom, -1, 1))))


def extract_pose(video_bytes: bytes, max_frames: int = 900, sample_every: int = 2):
    """Return world landmarks, image landmarks, sampled frame and timestamps."""
    suffix = ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        path = f.name
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        os.unlink(path)
        raise ValueError("Could not open this video. Try exporting it as MP4 (H.264) and uploading again.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    world_frames, image_frames, times = [], [], []
    preview = None
    frame_i = 0
    try:
        with POSE.Pose(static_image_mode=False, model_complexity=2,
                       smooth_landmarks=True, enable_segmentation=False,
                       min_detection_confidence=0.55,
                       min_tracking_confidence=0.55) as pose:
            while cap.isOpened() and len(world_frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_i % sample_every == 0:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = pose.process(rgb)
                    if result.pose_world_landmarks and result.pose_landmarks:
                        world = np.array([[p.x, p.y, p.z, p.visibility]
                                          for p in result.pose_world_landmarks.landmark], dtype=float)
                        image = np.array([[p.x, p.y, p.z, p.visibility]
                                          for p in result.pose_landmarks.landmark], dtype=float)
                        world_frames.append(world)
                        image_frames.append(image)
                        times.append(frame_i / fps)
                        if preview is None:
                            preview = rgb.copy()
                frame_i += 1
    finally:
        cap.release()
        os.unlink(path)
    if len(world_frames) < 8:
        raise ValueError("Too few usable poses detected. Film the whole body in good light and keep the skier visible for longer.")
    return np.stack(world_frames), np.stack(image_frames), np.asarray(times), fps, preview


def extract_features(poses: np.ndarray) -> pd.DataFrame:
    rows = []
    for p in poses:
        row = {}
        for side in ("left", "right"):
            hip, knee, ankle = (p[L[f"{side}_{part}"], :3] for part in ("hip", "knee", "ankle"))
            shoulder, elbow, wrist = (p[L[f"{side}_{part}"], :3] for part in ("shoulder", "elbow", "wrist"))
            row[f"{side}_knee_flexion"] = 180.0 - angle(hip, knee, ankle)
            row[f"{side}_hip_angle"] = angle(shoulder, hip, knee)
            row[f"{side}_elbow_angle"] = angle(shoulder, elbow, wrist)
            row[f"{side}_arm_reach"] = float(np.linalg.norm(wrist - shoulder))
            row[f"{side}_leg_extension"] = float(np.linalg.norm(ankle - hip))

        shoulder_mid = (p[11, :3] + p[12, :3]) / 2
        pelvis_mid = (p[23, :3] + p[24, :3]) / 2
        torso = shoulder_mid - pelvis_mid
        # Proxies are body-relative model estimates; they are not calibrated world angles.
        row["trunk_lean_proxy"] = vector_angle_deg(torso, np.array([0.0, 1.0, 0.0]))
        row["shoulder_tilt_proxy"] = vector_angle_deg(p[11, :3] - p[12, :3], np.array([1.0, 0.0, 0.0]))
        row["hip_tilt_proxy"] = vector_angle_deg(p[23, :3] - p[24, :3], np.array([1.0, 0.0, 0.0]))
        shoulder_width = max(np.linalg.norm(p[11, :3] - p[12, :3]), 1e-4)
        row["stance_width_proxy"] = float(np.linalg.norm(p[27, :3] - p[28, :3]) / shoulder_width)

        # Pelvis-centered and torso-scaled coordinates help compare body shape across clips.
        scale = max(np.linalg.norm(torso), 1e-4)
        for name in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                     "left_wrist", "right_wrist", "left_hip", "right_hip",
                     "left_knee", "right_knee", "left_ankle", "right_ankle"):
            xyz = (p[L[name], :3] - pelvis_mid) / scale
            row[f"{name}_x"], row[f"{name}_y"], row[f"{name}_z"] = xyz.tolist()
        rows.append(row)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").fillna(0)


def resample(df: pd.DataFrame, n: int = 180) -> pd.DataFrame:
    if len(df) == 1:
        return pd.DataFrame(np.repeat(df.to_numpy(), n, axis=0), columns=df.columns)
    x = np.linspace(0, 1, len(df))
    xi = np.linspace(0, 1, n)
    return pd.DataFrame({c: interp1d(x, df[c].to_numpy(), kind="linear")(xi) for c in df.columns})


def align_and_compare(user_df: pd.DataFrame, ref_dfs: list[pd.DataFrame]):
    """Time-normalize clips; comparison is descriptive, not a validated skill score."""
    user = resample(user_df)
    refs = [resample(r) for r in ref_dfs]
    common = [c for c in user.columns if all(c in r.columns for r in refs)]
    ref = pd.concat([r[common] for r in refs]).groupby(level=0).mean()
    delta = (user[common] - ref[common]).abs().mean().sort_values(ascending=False)
    return user, ref, delta


def draw_skeleton_2d(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    for a, b in SKELETON_EDGES:
        if landmarks[a, 3] > 0.35 and landmarks[b, 3] > 0.35:
            pa = (int(landmarks[a, 0] * w), int(landmarks[a, 1] * h))
            pb = (int(landmarks[b, 0] * w), int(landmarks[b, 1] * h))
            cv2.line(out, pa, pb, (40, 220, 80), 3, cv2.LINE_AA)
    for idx in set(i for edge in SKELETON_EDGES for i in edge):
        if landmarks[idx, 3] > 0.35:
            pt = (int(landmarks[idx, 0] * w), int(landmarks[idx, 1] * h))
            cv2.circle(out, pt, 5, (255, 180, 30), -1, cv2.LINE_AA)
    return out


def skeleton_3d(pose: np.ndarray, title: str):
    xyz = pose[:, :3]
    fig = go.Figure()
    for a, b in SKELETON_EDGES:
        fig.add_trace(go.Scatter3d(x=[xyz[a, 0], xyz[b, 0]], y=[xyz[a, 1], xyz[b, 1]],
                                   z=[xyz[a, 2], xyz[b, 2]], mode="lines", line=dict(width=7),
                                   showlegend=False, hoverinfo="skip"))
    ids = sorted(set(i for edge in SKELETON_EDGES for i in edge))
    fig.add_trace(go.Scatter3d(x=xyz[ids, 0], y=xyz[ids, 1], z=xyz[ids, 2],
                               mode="markers+text", text=[str(i) for i in ids],
                               textposition="top center", marker=dict(size=4), showlegend=False))
    fig.update_layout(title=title, height=460, margin=dict(l=0, r=0, t=42, b=0),
                      scene=dict(aspectmode="data", xaxis_title="X", yaxis_title="Y", zaxis_title="Z"))
    return fig


def technique_notes(style: str, feature: str) -> str:
    notes = {
        "left_knee_flexion": "Review how the left leg loads and extends through the stride. More or less flexion is not inherently better; inspect the same phase and terrain.",
        "right_knee_flexion": "Review how the right leg loads and extends through the stride. Check whether the difference is consistent across repeated cycles.",
        "left_hip_angle": "Review left-side hip and trunk relationship through the push and recovery phases.",
        "right_hip_angle": "Review right-side hip and trunk relationship through the push and recovery phases.",
        "left_elbow_angle": "Review left arm recovery and pole-hand position. Pole timing itself is not measured by this feature.",
        "right_elbow_angle": "Review right arm recovery and pole-hand position. Pole timing itself is not measured by this feature.",
        "trunk_lean_proxy": "Review torso inclination and whether it changes smoothly across the stride. This proxy is sensitive to pose-estimation orientation.",
        "stance_width_proxy": "Review leg separation and balance strategy. Skate and classic naturally use different ski-track patterns.",
        "shoulder_tilt_proxy": "Review upper-body side-to-side alignment and whether it is stable during weight transfer.",
        "hip_tilt_proxy": "Review pelvis alignment during weight transfer and single-leg support.",
    }
    base = notes.get(feature, "Inspect this movement feature in the original clip; it is a visual comparison cue, not a diagnosis of faulty technique.")
    if style == "Classic":
        return "Classic technique context: interpret this alongside kick timing, glide, and pole action. " + base
    return "Skate technique context: interpret this alongside lateral weight transfer, glide, and pole action. " + base


def analyze_group(style: str, user_files, ref_files, user_views, ref_views):
    results = []
    cache = {}
    def process(file_obj, role, view):
        key = (role, file_obj.name)
        if key not in cache:
            pose, image_pose, times, fps, preview = extract_pose(file_obj.getvalue())
            cache[key] = {"pose": pose, "image_pose": image_pose, "times": times,
                          "fps": fps, "preview": preview, "features": extract_features(pose)}
        item = cache[key]
        item["view"] = view
        item["name"] = file_obj.name
        item["role"] = role
        return item

    users_by_view, refs_by_view = defaultdict(list), defaultdict(list)
    for f in user_files:
        users_by_view[user_views[f.name]].append(process(f, "user", user_views[f.name]))
    for f in ref_files:
        refs_by_view[ref_views[f.name]].append(process(f, "reference", ref_views[f.name]))

    for view, user_items in users_by_view.items():
        matching_refs = refs_by_view.get(view, [])
        if not matching_refs:
            st.warning(f"{style} · {view}: no reference clips assigned to this same view, so these clips are pose-tracked but not compared.")
            for item in user_items:
                results.append({"style": style, "view": view, "user": item, "comparison": None})
            continue
        for item in user_items:
            ucurve, rcurve, delta = align_and_compare(item["features"], [r["features"] for r in matching_refs])
            results.append({"style": style, "view": view, "user": item,
                            "refs": matching_refs, "ucurve": ucurve, "rcurve": rcurve, "delta": delta})
    # Also process reference-only view groups for user-facing coverage notice.
    for view in refs_by_view:
        if view not in users_by_view:
            st.info(f"{style} · {view}: reference footage uploaded, but no personal clip was assigned to this view.")
    return results


with st.sidebar:
    st.header("Recording checklist")
    st.markdown("- Keep the full skier in frame, including feet and poles where possible.\n- Prefer steady footage and bright, even light.\n- Match camera view between your clip and reference clip.\n- Compare similar technique, terrain, and speed.")
    st.warning("Single-camera pose estimates are not true ski-environment 3D. Unsynchronized views are analyzed separately, never fused into a fake 3D reconstruction.")
    st.caption("Recommended: MP4/H.264. Processing is local to this Streamlit app session.")

st.subheader("1 · Add your footage")
st.write("Upload personal clips and reference clips for each technique. Assign a camera perspective to every clip so comparisons stay view-matched.")

all_results = []
tabs = st.tabs(["⛷️ Skate skiing", "🎿 Classic skiing"])
for tab, style in zip(tabs, ["Skate", "Classic"]):
    with tab:
        left, right = st.columns(2)
        with left:
            st.markdown("**Your clips**")
            user_files = st.file_uploader(f"Upload your {style.lower()} videos", type=["mp4", "mov", "avi", "m4v"],
                                          accept_multiple_files=True, key=f"{style}_user")
        with right:
            st.markdown("**Reference skier clips**")
            ref_files = st.file_uploader(f"Upload stronger {style.lower()} skier videos", type=["mp4", "mov", "avi", "m4v"],
                                         accept_multiple_files=True, key=f"{style}_ref")
        views = ["Side view", "Front view", "Rear view", "Front 3/4 view", "Rear 3/4 view", "Other / mixed"]
        user_view_map, ref_view_map = {}, {}
        if user_files:
            st.markdown("**Label your camera angles**")
            cols = st.columns(2)
            for i, f in enumerate(user_files):
                with cols[i % 2]:
                    user_view_map[f.name] = st.selectbox(f.name, views, key=f"{style}_uv_{i}")
        if ref_files:
            st.markdown("**Label reference camera angles**")
            cols = st.columns(2)
            for i, f in enumerate(ref_files):
                with cols[i % 2]:
                    ref_view_map[f.name] = st.selectbox(f.name, views, key=f"{style}_rv_{i}")
        if st.button(f"Analyze {style.lower()} technique", type="primary", key=f"{style}_analyze",
                     disabled=not bool(user_files)):
            try:
                with st.spinner(f"Tracking {style.lower()} body movement across uploaded clips..."):
                    results = analyze_group(style, user_files or [], ref_files or [], user_view_map, ref_view_map)
                all_results.extend(results)
                st.session_state[f"results_{style}"] = results
                st.success(f"Finished processing {len(results)} {style.lower()} clip comparison(s).")
            except Exception as exc:
                st.error(f"Analysis stopped: {exc}")
                st.exception(exc)

        results = st.session_state.get(f"results_{style}", [])
        if results:
            st.divider()
            st.subheader(f"2 · {style} analysis results")
            for i, result in enumerate(results):
                user = result["user"]
                with st.expander(f"{user['name']} · {result['view']}", expanded=(i == 0)):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(draw_skeleton_2d(user["preview"], user["image_pose"][0]), caption="Detected 2D joint overlay · sampled frame", use_container_width=True)
                    with c2:
                        st.plotly_chart(skeleton_3d(user["pose"][len(user["pose"]) // 2], "Estimated body-relative 3D pose"), use_container_width=True)
                    st.caption(f"{len(user['pose'])} detected pose samples · {user['times'][-1]:.1f}s analyzed · {result['view']}")
                    if result.get("comparison") is None:
                        st.info("Pose tracking is available, but a same-angle reference clip is needed for a matched comparison.")
                    else:
                        delta = result["delta"]
                        metric_rows = []
                        for feature, value in delta.head(12).items():
                            metric_rows.append({"Movement feature": feature, "Mean absolute difference": round(float(value), 4),
                                                "Review cue": technique_notes(style, feature)})
                        st.markdown("**Largest movement differences from the reference average**")
                        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
                        st.caption("A larger difference does not mean worse technique. This is a movement similarity cue, not an elite-skiing score.")
                        feature = st.selectbox("Explore a movement curve", list(delta.index[:min(14, len(delta))]),
                                               key=f"{style}_feature_{i}")
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(y=result["ucurve"][feature], name="You", line=dict(width=3)))
                        fig.add_trace(go.Scatter(y=result["rcurve"][feature], name="Reference average", line=dict(width=3)))
                        fig.update_layout(xaxis_title="Normalized clip progress (0–100%)", yaxis_title=feature,
                                          height=360, legend=dict(orientation="h"))
                        st.plotly_chart(fig, use_container_width=True)
                        st.markdown("**Coaching review cue**")
                        st.write(technique_notes(style, feature))
                        st.markdown("**Reference clips used**")
                        st.write(", ".join(r["name"] for r in result["refs"]))

st.divider()
st.subheader("3 · Export and next steps")
export_rows = []
for style in ("Skate", "Classic"):
    for r in st.session_state.get(f"results_{style}", []):
        if r.get("comparison") is not None:
            for feature, value in r["delta"].items():
                export_rows.append({"technique": style, "camera_view": r["view"], "your_video": r["user"]["name"],
                                    "feature": feature, "mean_absolute_difference": float(value),
                                    "reference_videos": "; ".join(x["name"] for x in r["refs"])})
if export_rows:
    report = pd.DataFrame(export_rows)
    st.download_button("Download movement comparison CSV", report.to_csv(index=False).encode("utf-8"),
                       file_name="nordic_ski_movement_comparison.csv", mime="text/csv")
else:
    st.info("Run an analysis above to create a downloadable comparison report.")

st.markdown("**Current limitations**")
st.markdown("- Camera perspectives are matched by your labels; the app does not automatically recognize camera angle.\n- Clips are normalized by total clip duration, not yet segmented into individual kick/glide or skate cycles.\n- MediaPipe body landmarks do not reliably track skis, poles, snow contact, force, speed, or true world coordinates.\n- Classic and skate labels provide different coaching context, but this prototype does not yet validate technique-specific performance metrics.\n- Use repeated recordings and a qualified coach to interpret differences before changing technique.")
st.caption("Nordic Ski AI Coach v0.2 · Research prototype, not a validated biomechanical assessment tool.")
