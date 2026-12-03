import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")

PALETTE = ["#e63946", "#2463eb", "#16a34a", "#9333ea", "#ea580c",
           "#0891b2", "#be185d", "#64748b", "#a16207", "#0f766e"]

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
div[data-testid="stMetric"] {background: #f5f7fb; padding: 12px; border-radius: 10px;}
.small-note {color: #64748b; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Plot Digitizer")
st.caption("Upload a graph, calibrate its axes, click data points, and export the coordinates.")

# ---------- Session state ----------
defaults = {
    "image": None, "image_name": None, "calibration": {},
    "datasets": [], "active_dataset": 0, "last_click": None,
    "click_mode": "Add data point", "image_version": 0
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

def reset_for_new_image(image, name):
    st.session_state.image = image
    st.session_state.image_name = name
    st.session_state.calibration = {}
    st.session_state.datasets = []
    st.session_state.active_dataset = 0
    st.session_state.last_click = None
    st.session_state.image_version += 1

def image_for_display(base_image):
    """Return a copy with calibration and data-point markers drawn on it."""
    shown = base_image.convert("RGB").copy()
    draw = ImageDraw.Draw(shown)
    cal = st.session_state.calibration
    marker_specs = [
        ("origin", "#facc15", "O"),
        ("x_ref", "#22c55e", "X"),
        ("y_ref", "#a855f7", "Y"),
    ]
    for name, color, label in marker_specs:
        if name in cal:
            x, y = cal[name]
            r = max(5, round(min(shown.size) * 0.006))
            draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="black", width=2)
            draw.text((x+r+3, y-r-3), label, fill=color, stroke_width=1, stroke_fill="black")
    for i, dataset in enumerate(st.session_state.datasets):
        color = dataset["color"]
        for point in dataset["points"]:
            x, y = point["px"], point["py"]
            # Rows manually added in the editable table have no source-image location.
            if x is None or y is None:
                continue
            r = max(4, round(min(shown.size) * 0.004))
            draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white", width=2)
    return shown

def coordinate_from_pixel(px, py, cal, x_scale, y_scale):
    """Map a pixel to graph coordinates using two calibrated image-axis vectors."""
    required = ["origin", "x_ref", "y_ref", "origin_values", "x_ref_value", "y_ref_value"]
    if not all(k in cal for k in required):
        raise ValueError("Please finish all three calibration clicks and enter their values.")
    ox, oy = cal["origin"]
    xx, xy = cal["x_ref"]
    yx, yy = cal["y_ref"]
    matrix = np.array([[xx - ox, yx - ox], [xy - oy, yy - oy]], dtype=float)
    if abs(np.linalg.det(matrix)) < 1e-8:
        raise ValueError("The origin and reference points must not lie on the same line.")
    coefficients = np.linalg.solve(matrix, np.array([px - ox, py - oy], dtype=float))
    x0, y0 = cal["origin_values"]
    xv, yv = cal["x_ref_value"], cal["y_ref_value"]
    # Coefficients represent fractions of the origin-to-reference vectors.
    if x_scale == "Logarithmic":
        if x0 <= 0 or xv <= 0:
            raise ValueError("Logarithmic x-axis calibration values must be positive.")
        x = 10 ** (math.log10(x0) + coefficients[0] * (math.log10(xv) - math.log10(x0)))
    else:
        x = x0 + coefficients[0] * (xv - x0)
    if y_scale == "Logarithmic":
        if y0 <= 0 or yv <= 0:
            raise ValueError("Logarithmic y-axis calibration values must be positive.")
        y = 10 ** (math.log10(y0) + coefficients[1] * (math.log10(yv) - math.log10(y0)))
    else:
        y = y0 + coefficients[1] * (yv - y0)
    return float(x), float(y)

def pixel_from_coordinate(x, y, cal, x_scale, y_scale):
    """Map graph coordinates back to their image pixel positions."""
    ox, oy = cal["origin"]
    xx, xy = cal["x_ref"]
    yx, yy = cal["y_ref"]
    x0, y0 = cal["origin_values"]
    xv, yv = cal["x_ref_value"], cal["y_ref_value"]

    if x_scale == "Logarithmic":
        if min(x, x0, xv) <= 0:
            raise ValueError("Logarithmic x-axis values must be positive.")
        cx = (math.log10(x) - math.log10(x0)) / (math.log10(xv) - math.log10(x0))
    else:
        if xv == x0:
            raise ValueError("The x reference value must differ from the origin x value.")
        cx = (x - x0) / (xv - x0)

    if y_scale == "Logarithmic":
        if min(y, y0, yv) <= 0:
            raise ValueError("Logarithmic y-axis values must be positive.")
        cy = (math.log10(y) - math.log10(y0)) / (math.log10(yv) - math.log10(y0))
    else:
        if yv == y0:
            raise ValueError("The y reference value must differ from the origin y value.")
        cy = (y - y0) / (yv - y0)

    px = ox + cx * (xx - ox) + cy * (yx - ox)
    py = oy + cx * (xy - oy) + cy * (yy - oy)
    return int(round(px)), int(round(py))

def csv_bytes():
    """Create the required two-header-row, side-by-side dataset CSV layout."""
    datasets = st.session_state.datasets
    x_label = st.session_state.get("x_label", "x")
    y_label = st.session_state.get("y_label", "y")
    max_points = max((len(d["points"]) for d in datasets), default=0)
    rows = []
    first = []
    second = []
    for d in datasets:
        first.extend([d["name"], ""])
        second.extend([x_label, y_label])
    rows.append(first)
    rows.append(second)
    for i in range(max_points):
        row = []
        for d in datasets:
            if i < len(d["points"]):
                row.extend([d["points"][i]["x"], d["points"][i]["y"]])
            else:
                row.extend(["", ""])
        rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.to_csv(index=False, header=False).encode("utf-8-sig")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("1. Upload graph")
    uploaded = st.file_uploader(
        "Choose a graph image",
        type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
        help="Colour and greyscale images are supported. The first frame of an animated GIF is used."
    )
    if uploaded is not None:
        try:
            raw = Image.open(uploaded)
            raw.seek(0)
            loaded = ImageOps.exif_transpose(raw).convert("RGB")
            if (st.session_state.image_name != uploaded.name or st.session_state.image is None):
                reset_for_new_image(loaded, uploaded.name)
        except Exception as exc:
            st.error(f"Could not open this image: {exc}")

    st.divider()
    st.header("2. Axis settings")
    x_label = st.text_input("X-axis label", value=st.session_state.get("x_label", "x"))
    y_label = st.text_input("Y-axis label", value=st.session_state.get("y_label", "y"))
    st.session_state.x_label = x_label
    st.session_state.y_label = y_label
    x_scale = st.selectbox("X-axis scale", ["Linear", "Logarithmic"])
    y_scale = st.selectbox("Y-axis scale", ["Linear", "Logarithmic"])
    st.caption("Choose Logarithmic for a log axis; choose Linear for a normal axis. Semi-log plots use one of each.")

    st.divider()
    st.header("3. Calibration values")
    st.caption("Click the origin, then one known point on each axis. Enter the graph values for those locations.")
    oxv = st.number_input("Origin x value", value=0.0, format="%.6g")
    oyv = st.number_input("Origin y value", value=0.0, format="%.6g")
    xrv = st.number_input("X reference value", value=1.0, format="%.6g")
    yrv = st.number_input("Y reference value", value=1.0, format="%.6g")
    st.session_state.calibration["origin_values"] = (oxv, oyv)
    st.session_state.calibration["x_ref_value"] = xrv
    st.session_state.calibration["y_ref_value"] = yrv

    st.divider()
    st.header("4. Display")
    zoom = st.slider("Image display width (zoom)", min_value=450, max_value=1400, value=900, step=50)

# ---------- Main workspace ----------
if st.session_state.image is None:
    st.info("Start by uploading a graph image using the panel on the left.")
    st.markdown("""
    **Workflow**
    1. Upload a graph image.
    2. Choose the axis scales and labels.
    3. Select a calibration action and click the matching location on the image.
    4. Create a dataset and click its data points.
    5. Review or edit the table, then download the CSV.
    """)
    st.stop()

left, right = st.columns([1.65, 1], gap="large")
with left:
    st.subheader("Graph workspace")
    mode = st.radio(
        "Click action",
        ["Set origin", "Set x-axis reference", "Set y-axis reference", "Add data point"],
        horizontal=True,
        key="click_mode"
    )
    mode_to_key = {
        "Set origin": "origin",
        "Set x-axis reference": "x_ref",
        "Set y-axis reference": "y_ref"
    }
    st.caption("Click the image once for the selected action. Calibration points can be selected anywhere along their respective axes.")
    display_image = image_for_display(st.session_state.image)
    display_width = min(zoom, max(300, display_image.width))
    click = streamlit_image_coordinates(
        display_image,
        width=display_width,
        key=f"plot_click_{st.session_state.image_version}_{mode}"
    )

    if click is not None and "x" in click and "y" in click:
        # The component reports coordinates in the source image coordinate system.
        px, py = int(round(click["x"])), int(round(click["y"]))
        signature = (mode, px, py)
        if signature != st.session_state.last_click:
            st.session_state.last_click = signature
            if mode in mode_to_key:
                st.session_state.calibration[mode_to_key[mode]] = (px, py)
                st.rerun()
            elif mode == "Add data point":
                cal = st.session_state.calibration
                if not all(k in cal for k in ["origin", "x_ref", "y_ref"]):
                    st.warning("Calibrate the origin and both axis reference points before adding data.")
                elif not st.session_state.datasets:
                    st.warning("Create a dataset first using the panel on the right.")
                else:
                    try:
                        xv, yv = coordinate_from_pixel(px, py, cal, x_scale, y_scale)
                        active = st.session_state.active_dataset
                        st.session_state.datasets[active]["points"].append(
                            {"x": xv, "y": yv, "px": px, "py": py}
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

with right:
    st.subheader("Dataset manager")
    with st.form("new_dataset_form", clear_on_submit=True):
        new_name = st.text_input("New dataset name", placeholder="e.g. Experimental data")
        add_dataset = st.form_submit_button("＋ Create dataset", use_container_width=True)
    if add_dataset:
        if not new_name.strip():
            st.warning("Enter a name for the dataset.")
        else:
            color = PALETTE[len(st.session_state.datasets) % len(PALETTE)]
            st.session_state.datasets.append({"name": new_name.strip(), "color": color, "points": []})
            st.session_state.active_dataset = len(st.session_state.datasets) - 1
            st.rerun()

    if st.session_state.datasets:
        names = [f'{i+1}. {d["name"]}' for i, d in enumerate(st.session_state.datasets)]
        selected = st.selectbox(
            "Active dataset",
            options=list(range(len(names))),
            format_func=lambda i: names[i],
            index=min(st.session_state.active_dataset, len(names)-1)
        )
        st.session_state.active_dataset = selected
        dataset = st.session_state.datasets[selected]
        st.markdown(
            f'<span style="color:{dataset["color"]};font-weight:700">●</span> '
            f'**{dataset["name"]}** · {len(dataset["points"])} points',
            unsafe_allow_html=True
        )
        renamed = st.text_input("Rename selected dataset", value=dataset["name"], key=f"rename_{selected}")
        if renamed != dataset["name"]:
            dataset["name"] = renamed
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Undo last point", use_container_width=True, disabled=not dataset["points"]):
                dataset["points"].pop()
                st.rerun()
        with c2:
            if st.button("Delete dataset", use_container_width=True):
                st.session_state.datasets.pop(selected)
                st.session_state.active_dataset = max(0, selected - 1)
                st.rerun()
    else:
        st.info("Create your first dataset to begin digitizing.")

    st.divider()
    st.subheader("Digitized data")
    if st.session_state.datasets:
        for i, dataset in enumerate(st.session_state.datasets):
            st.markdown(f'**{dataset["name"]}**')
            # Change the widget key after applying edits so the table refreshes
            # from the updated dataset rather than retaining stale editor state.
            revision_key = f"editor_revision_{i}"
            editor_revision = st.session_state.get(revision_key, 0)
            editor_key = f"editor_{i}_{editor_revision}"
            source_df = pd.DataFrame(
                [{"x": p["x"], "y": p["y"]} for p in dataset["points"]],
                columns=["x", "y"]
            )
            # Keep edits inside a form so the app does not rerun after every cell
            # interaction. The user applies the changes with the button below.
            st.caption("Edit cells, add rows, or delete rows, then press Update points on graph.")
            with st.form(f"edit_form_{i}"):
                edited = st.data_editor(
                    source_df,
                    num_rows="dynamic",
                    use_container_width=True,
                    key=editor_key,
                    column_config={
                        "x": st.column_config.NumberColumn(st.session_state.x_label, format="%.6g"),
                        "y": st.column_config.NumberColumn(st.session_state.y_label, format="%.6g")
                    }
                )
                apply_edits = st.form_submit_button("Update points on graph", use_container_width=True)

            if apply_edits:
                new_points = []
                cal = st.session_state.calibration
                calibrated = all(k in cal for k in [
                    "origin", "x_ref", "y_ref", "origin_values",
                    "x_ref_value", "y_ref_value"
                ])
                for j, row in edited.iterrows():
                    try:
                        xv, yv = float(row["x"]), float(row["y"])
                    except (TypeError, ValueError):
                        continue
                    try:
                        if calibrated:
                            px, py = pixel_from_coordinate(xv, yv, cal, x_scale, y_scale)
                        elif j < len(dataset["points"]):
                            px, py = dataset["points"][j]["px"], dataset["points"][j]["py"]
                        else:
                            px, py = None, None
                    except (ValueError, ZeroDivisionError):
                        px, py = (dataset["points"][j]["px"], dataset["points"][j]["py"]) if j < len(dataset["points"]) else (None, None)
                    new_points.append({"x": xv, "y": yv, "px": px, "py": py})

                dataset["points"] = new_points
                st.session_state[revision_key] = editor_revision + 1
                st.rerun()

    else:
        st.caption("Your clicked coordinates will appear here.")

    st.divider()
    st.download_button(
        "⬇ Download CSV",
        data=csv_bytes() if st.session_state.datasets else b"",
        file_name="digitized_data.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=not st.session_state.datasets
    )

st.divider()
st.caption("Tip: For accurate calibration, use widely separated reference points on each axis. For rotated scans, choose points along the visible axis directions.")
