"""'Model performance' tab: compare all trained models and help read the results."""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ecg_cardioai import config
from ecg_cardioai.models import DISPLAY_NAMES

NAMES = {**DISPLAY_NAMES, "details_only": "Details only (no image)"}
VERSION_SHORT = {"A (image only)": "A · image only", "B (image + details)": "B · image + details",
                 "Details only (no image)": "Details only"}

# Colours validated with the dataviz palette checker (colour-blind safe, both themes).
PALETTES = {
    "light": {
        "classes": {"AH": "#257de0", "MI": "#f47230", "HMI": "#00b894", "NP": "#f2a600"},
        "versions": {"A · image only": "#ee7fac", "B · image + details": "#008a17"},
        "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6",
        "seq": ["#eaf2fc", "#1f5fb0"],
    },
    "dark": {
        "classes": {"AH": "#338ced", "MI": "#e76624", "HMI": "#00a888", "NP": "#d28e05"},
        "versions": {"A · image only": "#e24d8b", "B · image + details": "#0aac23"},
        "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#2c3340",
        "seq": ["#16253a", "#5aa2f0"],
    },
}


def palette():
    theme = getattr(getattr(st.context, "theme", None), "type", None) or "light"
    return PALETTES["dark" if theme == "dark" else "light"]


def style(chart, pal):
    """Recessive axes and grid in the theme's ink colours; transparent background."""
    return (chart.configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=pal["ink2"], titleColor=pal["ink2"], gridColor=pal["grid"],
                            domainColor=pal["grid"], tickColor=pal["grid"], labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=pal["ink"], titleColor=pal["ink2"], labelFontSize=12, orient="top")
            .configure_text(color=pal["ink"]))


# ----------------------------------------------------------------------------- data

def load_results(runs_dir):
    results = []
    for path in sorted(Path(runs_dir).glob("*/test_metrics.json")):
        r = json.loads(path.read_text())
        r["name"] = NAMES.get(r["model"], r["model"])
        r["vshort"] = VERSION_SHORT.get(r["version"], r["version"])
        r["label"] = f"{r['name']} – {r['vshort']}" if r["model"] != "details_only" else r["name"]
        r["run_dir"] = path.parent
        results.append(r)
    return results


def in_progress(runs_dir):
    rows = []
    for run_dir in sorted(Path(runs_dir).glob("*/config.json")):
        run_dir = run_dir.parent
        if (run_dir / "test_metrics.json").exists():
            continue
        cfg = json.loads((run_dir / "config.json").read_text())
        hist = run_dir / "history.csv"
        h = pd.read_csv(hist) if hist.exists() else pd.DataFrame()
        rows.append({
            "Model": NAMES.get(cfg["model_name"], cfg["model_name"]),
            "Version": "B · image + details" if cfg["use_features"] else "A · image only",
            "Status": "finished, not tested yet" if (run_dir / "DONE").exists() else "training",
            "Epochs done": len(h),
            "Best validation macro F1": round(h["val_macro_f1"].max(), 3) if len(h) else None,
        })
    return pd.DataFrame(rows)


def results_table(results):
    rows = []
    for r in results:
        pc = r["per_class"]
        rows.append({
            "Model": r["name"], "Version": r["vshort"],
            "Macro F1": r["macro_f1"], "Accuracy": r["accuracy"],
            **{f"F1 {c}": pc[c]["f1-score"] for c in config.CLASSES},
            "MI recall": pc["MI"]["recall"] * 100,
            "Parameters (M)": r["parameters_millions"] if r["model"] != "details_only" else np.nan,
            "CPU ms / ECG": r.get("cpu_ms_per_image") or np.nan,
        })
    return pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- insights

def insights(results):
    """Plain-language findings computed from the results."""
    image_runs = [r for r in results if r["model"] != "details_only"]
    baseline = next((r for r in results if r["model"] == "details_only"), None)
    notes = []
    if not image_runs:
        if baseline:
            notes.append(f"Only the **patient-details-only baseline** is tested so far: macro F1 "
                         f"**{baseline['macro_f1']:.2f}**. Image models must beat this to show the ECG image adds value.")
        return notes

    best = max(image_runs, key=lambda r: r["macro_f1"])
    line = f"🏆 **Best overall:** {best['label']} – macro F1 **{best['macro_f1']:.2f}**"
    if baseline:
        diff = best["macro_f1"] - baseline["macro_f1"]
        line += (f", **{diff:+.2f}** compared with patient details alone ({baseline['macro_f1']:.2f}) – "
                 + ("the ECG image clearly adds information." if diff > 0.02 else "the image adds little so far."))
    notes.append(line)

    pairs = {}
    for r in image_runs:
        pairs.setdefault(r["model"], {})[r["version"][0]] = r["macro_f1"]
    both = {m: v for m, v in pairs.items() if "A" in v and "B" in v}
    if both:
        gains = [v["B"] - v["A"] for v in both.values()]
        better = sum(g > 0 for g in gains)
        notes.append(f"➕ **Do patient details help?** Version B beat version A for **{better} of {len(both)}** "
                     f"model(s); average change in macro F1 **{np.mean(gains):+.3f}**.")

    mi = max(image_runs, key=lambda r: r["per_class"]["MI"]["recall"])
    n_mi = int(mi["per_class"]["MI"]["support"])
    found = round(mi["per_class"]["MI"]["recall"] * n_mi)
    notes.append(f"❤️ **Best at finding recent heart attacks (MI):** {mi['label']} – finds **{found} of {n_mi}** "
                 f"MI cases in the test set ({mi['per_class']['MI']['recall']:.0%} recall).")

    cm = np.array(best["confusion_matrix"])
    off = cm.copy()
    np.fill_diagonal(off, 0)
    t, p = np.unravel_index(off.argmax(), off.shape)
    if off[t, p] > 0:
        notes.append(f"🔀 **Most common mistake** (best model): **{config.CLASSES[t]}** predicted as "
                     f"**{config.CLASSES[p]}** – {off[t, p]} ECGs.")

    sized = [r for r in image_runs if r.get("parameters_millions")]
    close = [r for r in sized if r["macro_f1"] >= best["macro_f1"] - 0.03]
    if close:
        small = min(close, key=lambda r: r["parameters_millions"])
        if small is not best:
            notes.append(f"💡 **Low-cost choice:** {small['label']} is almost as good (macro F1 {small['macro_f1']:.2f}) "
                         f"with only **{small['parameters_millions']:.1f}M** parameters "
                         f"({best['parameters_millions'] / small['parameters_millions']:.0f}× smaller than the best).")
        elif best["parameters_millions"] <= min(r["parameters_millions"] for r in sized) * 1.5:
            notes.append(f"💡 **Low-cost choice:** the best model is also the smallest one "
                         f"({best['parameters_millions']:.1f}M parameters).")
        else:
            notes.append(f"💡 **Low-cost choice:** no smaller model comes within 0.03 of the best score yet – "
                         f"the best model has {best['parameters_millions']:.1f}M parameters.")
    return notes


# ----------------------------------------------------------------------------- charts

def chart_macro_f1(df, baseline, pal):
    data = df[df["Version"] != "Details only"]
    order = (data.groupby("Model")["Macro F1"].max().sort_values(ascending=False).index.tolist())
    versions = list(pal["versions"])
    base = alt.Chart(data).encode(
        y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
        yOffset=alt.YOffset("Version:N", sort=versions),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.9}).encode(
        x=alt.X("Macro F1:Q", scale=alt.Scale(domain=[0, 1]), title="Test macro F1 (higher is better)"),
        color=alt.Color("Version:N", scale=alt.Scale(domain=versions, range=list(pal["versions"].values())),
                        title=None),
        tooltip=["Model", "Version", alt.Tooltip("Macro F1:Q", format=".3f"),
                 alt.Tooltip("Accuracy:Q", format=".3f"), alt.Tooltip("MI recall:Q", format=".0f", title="MI recall (%)")],
    )
    labels = base.mark_text(align="left", dx=4, fontSize=11).encode(
        x="Macro F1:Q", text=alt.Text("Macro F1:Q", format=".2f"))
    layers = [bars, labels]
    if baseline is not None:
        rule_df = pd.DataFrame({"x": [baseline], "t": [f"details only {baseline:.2f}"]})
        layers.append(alt.Chart(rule_df).mark_rule(strokeDash=[4, 4], color=pal["ink2"], strokeWidth=1.5)
                      .encode(x="x:Q", tooltip=alt.Tooltip("t:N", title="Baseline")))
    height = max(160, 70 * len(order))
    return style(alt.layer(*layers).properties(height=height), pal)


def chart_class_f1(df, pal):
    long = df.melt(id_vars=["Model", "Version"], value_vars=[f"F1 {c}" for c in config.CLASSES],
                   var_name="Class", value_name="F1")
    long["Class"] = long["Class"].str.replace("F1 ", "")
    long["Row"] = long["Model"] + " – " + long["Version"]
    rows = (df["Model"] + " – " + df["Version"]).tolist()
    base = alt.Chart(long).encode(
        x=alt.X("Class:N", sort=config.CLASSES, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("Row:N", sort=rows, title=None, axis=alt.Axis(labelLimit=260)),
    )
    cells = base.mark_rect(cornerRadius=3, stroke=pal["grid"], strokeWidth=1).encode(
        color=alt.Color("F1:Q", scale=alt.Scale(domain=[0, 1], range=pal["seq"]), title="F1",
                        legend=alt.Legend(orient="right", gradientLength=120)),
        tooltip=["Row:N", "Class:N", alt.Tooltip("F1:Q", format=".3f")],
    )
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text("F1:Q", format=".2f"),
        color=alt.condition("datum.F1 > 0.55", alt.value("#ffffff"), alt.value(pal["ink"])),
    )
    return style((cells + text).properties(height=max(120, 34 * len(rows))), pal)


def chart_size(df, pal):
    data = df[df["Version"] != "Details only"].dropna(subset=["Parameters (M)"])
    versions = list(pal["versions"])
    base = alt.Chart(data).encode(
        x=alt.X("Parameters (M):Q", scale=alt.Scale(type="log"), title="Parameters (millions, log scale) – smaller = cheaper",
                axis=alt.Axis(values=[0.1, 0.3, 1, 3, 10, 30], grid=False)),
        y=alt.Y("Macro F1:Q", scale=alt.Scale(zero=False), title="Test macro F1"),
    )
    points = base.mark_point(size=110, filled=True, opacity=1, stroke="white", strokeWidth=1.5).encode(
        color=alt.Color("Version:N", scale=alt.Scale(domain=versions, range=list(pal["versions"].values())), title=None),
        shape=alt.Shape("Version:N", sort=versions, title=None),
        tooltip=["Model", "Version", alt.Tooltip("Macro F1:Q", format=".3f"),
                 alt.Tooltip("Parameters (M):Q", format=".1f"), alt.Tooltip("CPU ms / ECG:Q", format=".0f")],
    )
    # One name per model (only on the version-A point), so labels don't overlap
    labels = base.transform_filter("datum.Version == 'A · image only'") \
        .mark_text(align="left", dx=9, dy=-6, fontSize=11, color=pal["ink2"]).encode(text="Model:N")
    return style((points + labels).properties(height=300), pal)


def chart_confusion(result, pal):
    cm = np.array(result["confusion_matrix"])
    rows = []
    for i, t in enumerate(config.CLASSES):
        total = cm[i].sum()
        for j, p in enumerate(config.CLASSES):
            rows.append({"True": t, "Predicted": p, "Count": int(cm[i, j]),
                         "Share": cm[i, j] / total if total else 0.0})
    data = pd.DataFrame(rows)
    data["Label"] = data.apply(lambda r: f"{r['Count']}  ({r['Share']:.0%})", axis=1)
    base = alt.Chart(data).encode(
        x=alt.X("Predicted:N", sort=config.CLASSES, title="Predicted class", axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("True:N", sort=config.CLASSES, title="True class (cardiologists)"),
    )
    cells = base.mark_rect(cornerRadius=3, stroke=pal["grid"], strokeWidth=1).encode(
        color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 1], range=pal["seq"]),
                        title="Share of row", legend=alt.Legend(format=".0%", orient="right", gradientLength=120)),
        tooltip=["True:N", "Predicted:N", "Count:Q", alt.Tooltip("Share:Q", format=".1%")],
    )
    text = base.mark_text(fontSize=12).encode(
        text="Label:N",
        color=alt.condition("datum.Share > 0.55", alt.value("#ffffff"), alt.value(pal["ink"])),
    )
    return style((cells + text).properties(height=260), pal)


def chart_history(run_dir, pal):
    path = Path(run_dir) / "history.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    long = h.melt(id_vars="epoch", value_vars=["train_macro_f1", "val_macro_f1"], var_name="Data", value_name="Macro F1")
    long["Data"] = long["Data"].map({"train_macro_f1": "Training", "val_macro_f1": "Validation"})
    colors = [pal["classes"]["AH"], pal["classes"]["MI"]]  # blue / orange: validated pair
    best_epoch = int(h.loc[h["val_macro_f1"].idxmax(), "epoch"])
    lines = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Macro F1:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Data:N", scale=alt.Scale(domain=["Validation", "Training"], range=colors), title=None,
                        legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=2)),
        strokeDash=alt.StrokeDash("Data:N", scale=alt.Scale(domain=["Validation", "Training"], range=[[1, 0], [5, 4]]),
                                  legend=None),
        tooltip=["epoch:Q", "Data:N", alt.Tooltip("Macro F1:Q", format=".3f")],
    )
    rule = alt.Chart(pd.DataFrame({"epoch": [best_epoch]})).mark_rule(color=pal["ink2"], strokeDash=[3, 3]).encode(
        x="epoch:Q", tooltip=alt.Tooltip("epoch:Q", title="Best epoch (kept)"))
    return style((lines + rule).properties(height=260), pal)


# ----------------------------------------------------------------------------- tab

def render(runs_dir):
    pal = palette()
    results = load_results(runs_dir)
    progress = in_progress(runs_dir)

    st.markdown("<div class='section'>Model performance on the test set</div>", unsafe_allow_html=True)
    st.caption("All scores come from the **test set** – 1,002 ECGs from patients the models never saw during "
               "training. Main score: **macro F1** (all 4 classes count equally, so the rare MI class matters).")

    if not results:
        st.info("No tested models yet. Results appear here as soon as a model finishes training and testing.")
    else:
        df = results_table(results)
        baseline = next((r["macro_f1"] for r in results if r["model"] == "details_only"), None)
        image_df = df[df["Version"] != "Details only"]

        # ---- headline numbers
        tiles = []
        if len(image_df):
            top = image_df.iloc[0]
            tiles += [("Best macro F1", f"{top['Macro F1']:.2f}", f"{top['Model']} – {top['Version']}"),
                      ("Best MI recall", f"{image_df['MI recall'].max():.0f}%",
                       "Share of real recent heart attacks that the best model for MI finds"),
                      ("Best accuracy", f"{image_df['Accuracy'].max():.0%}", None)]
        if baseline is not None:
            tiles.append(("Details-only baseline", f"{baseline:.2f}", "Logistic regression on patient details, no image"))
        for col, (label, value, tip) in zip(st.columns(4), tiles):
            with col.container(border=True):
                st.metric(label, value, help=tip)

        # ---- plain-language findings
        with st.container(border=True):
            st.markdown("<div class='section'>What the results say</div>", unsafe_allow_html=True)
            for note in insights(results):
                st.markdown(note)

        # ---- comparison charts
        if len(image_df):
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown("**Overall score per model** – pink = image only, green = image + details; "
                            "dashed line = patient details alone")
                st.altair_chart(chart_macro_f1(df, baseline, pal), width="stretch")
            with c2:
                st.markdown("**Score per class** – darker = better; shows which heart conditions each model finds well")
                st.altair_chart(chart_class_f1(image_df, pal), width="stretch")
            st.markdown("**Accuracy vs model size** – top-left is best: accurate and small (cheap to run)")
            st.altair_chart(chart_size(image_df, pal), width="stretch")

        st.markdown("**All results** (sorted by macro F1)")
        shown = df.copy()
        shown["Parameters (M)"] = shown["Parameters (M)"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
        shown["CPU ms / ECG"] = shown["CPU ms / ECG"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}")
        st.dataframe(shown, width="stretch", hide_index=True, height=36 * (len(df) + 1) + 4, column_config={
            **{c: st.column_config.NumberColumn(format="%.3f") for c in
               ["Macro F1", "Accuracy"] + [f"F1 {c}" for c in config.CLASSES]},
            "MI recall": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "Parameters (M)": st.column_config.TextColumn(),
            "CPU ms / ECG": st.column_config.TextColumn(),
        })

        # ---- one model in detail
        st.divider()
        st.markdown("<div class='section'>Look at one model in detail</div>", unsafe_allow_html=True)
        detail_runs = [r for r in results if r["model"] != "details_only"] or results
        chosen = st.selectbox("Model version", detail_runs, format_func=lambda r: r["label"],
                              index=int(np.argmax([r["macro_f1"] for r in detail_runs])))
        m = st.columns(4)
        m[0].metric("Macro F1", f"{chosen['macro_f1']:.3f}")
        m[1].metric("Accuracy", f"{chosen['accuracy']:.1%}")
        m[2].metric("MI recall", f"{chosen['per_class']['MI']['recall']:.0%}")
        if chosen.get("cpu_ms_per_image"):
            m[3].metric("Speed on a laptop CPU", f"{chosen['cpu_ms_per_image']:.0f} ms / ECG")

        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.markdown("**Confusion matrix** – rows: the real class, columns: what the model said. "
                        "The diagonal is correct; everything else is a mistake.")
            st.altair_chart(chart_confusion(chosen, pal), width="stretch")
        with d2:
            hist_chart = chart_history(chosen["run_dir"], pal)
            if hist_chart is not None:
                st.markdown("**Training curve** – validation is the honest score; a big gap to training "
                            "means memorising (overfitting). Dotted line: the epoch that was kept.")
                st.altair_chart(hist_chart, width="stretch")

        per_class = pd.DataFrame(chosen["per_class"]).T.reindex(config.CLASSES)
        per_class.insert(0, "Class", [f"{c} – {config.CLASS_NAMES[c]}" for c in config.CLASSES])
        per_class["support"] = per_class["support"].astype(int)
        per_class = per_class.rename(columns={"precision": "Precision", "recall": "Recall",
                                              "f1-score": "F1", "support": "Test ECGs"})
        st.dataframe(per_class, width="stretch", hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ["Precision", "Recall", "F1"]})

    if len(progress):
        st.markdown("**Not tested yet**")
        st.dataframe(progress, width="stretch", hide_index=True)

    with st.expander("How to read these scores"):
        st.markdown(
            "- **Accuracy** – share of all ECGs that were right. Can look high even if MI is always missed, "
            "because normal ECGs are so common.\n"
            "- **Precision** – when the model says a class, how often it is right.\n"
            "- **Recall** – of all real cases of a class, how many the model found. For MI this matters most "
            "(a missed heart attack is the worst mistake).\n"
            "- **F1** – one number that balances precision and recall (0 = useless, 1 = perfect).\n"
            "- **Macro F1** – the average F1 of the 4 classes; our main score.\n"
            "- **Version A vs B** – the same image model without / with the patient details. If B is higher, "
            "the details help.\n"
            "- **Details-only baseline** – a simple model that never sees the image; the image models should beat it.\n"
            "- **Parameters** – size of the model; fewer means it can run on cheaper hardware."
        )
