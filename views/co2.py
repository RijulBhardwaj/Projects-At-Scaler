import numpy as np
import plotly.express as px
import streamlit as st

from lab import co2 as lab
from lab.ui import insights_box, metric_cards, notebook_buttons, page_header


@st.cache_data
def _load():
    return lab.load()


@st.cache_resource(show_spinner="Training regression models (about 20 s, cached)...")
def _train(use_fuel: bool):
    return lab.train(_load(), use_fuel=use_fuel)


def render():
    df = _load()
    page_header("co2")
    notebook_buttons("co2")

    with st.sidebar:
        st.header("Filters")
        makes = st.multiselect("Make", sorted(df["Make"].unique()))
        classes = st.multiselect("Vehicle class", sorted(df["Vehicle Class"].unique()))
        fuels = st.multiselect("Fuel type", sorted(df["Fuel Name"].unique()))
        lo, hi = float(df[lab.ENGINE].min()), float(df[lab.ENGINE].max())
        engine = st.slider("Engine size (L)", lo, hi, (lo, hi), step=0.1)
        cyl = st.multiselect("Cylinders", sorted(df["Cylinders"].unique()))
    f = lab.apply_filters(df, makes, classes, None, engine, cyl)
    if fuels:
        f = f[f["Fuel Name"].isin(fuels)]
    if f.empty:
        st.warning("No vehicles match these filters.")
        return

    metric_cards([("Vehicles", f"{len(f):,}"), ("Mean CO2", f"{f[lab.TARGET].mean():.0f} g/km"),
                  ("Median CO2", f"{f[lab.TARGET].median():.0f} g/km"),
                  ("Range", f"{f[lab.TARGET].min():.0f} to {f[lab.TARGET].max():.0f} g/km")])
    insights_box(lab.insights(f))

    t_explore, t_model, t_pred = st.tabs(["Explore", "Model (held-out)", "Predict a vehicle"])
    with t_explore:
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(f, x=lab.TARGET, nbins=40, title="CO2 emissions distribution"),
                       width="stretch")
        b.plotly_chart(px.scatter(f, render_mode="svg", x=lab.ENGINE, y=lab.TARGET, color="Fuel Name", opacity=0.6,
                                  title="Engine size vs CO2 (colour = fuel)"), width="stretch")
        a, b = st.columns(2)
        by_fuel = f.groupby("Fuel Name")[lab.TARGET].mean().sort_values().reset_index()
        a.plotly_chart(px.bar(by_fuel, x=lab.TARGET, y="Fuel Name", orientation="h",
                              title="Mean CO2 by fuel type"), width="stretch")
        by_cls = f.groupby("Vehicle Class")[lab.TARGET].mean().sort_values().reset_index()
        b.plotly_chart(px.bar(by_cls, x=lab.TARGET, y="Vehicle Class", orientation="h",
                              title="Mean CO2 by vehicle class"), width="stretch")
        st.plotly_chart(px.box(f, x="Cylinders", y=lab.TARGET, title="CO2 by cylinder count"),
                        width="stretch")
        num = f.select_dtypes("number")
        st.plotly_chart(px.imshow(num.corr().round(2), text_auto=True, aspect="auto",
                                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Correlation of numeric columns"), width="stretch")
        st.markdown("**Multicollinearity (VIF) on the full dataset.** The three fuel-consumption columns "
                    "carry the same information (VIF in the hundreds or thousands), so the model keeps only "
                    "the combined L/100 km figure.")
        st.dataframe(lab.vif_table(df), hide_index=True, width="stretch")

    with t_model:
        use_fuel = st.toggle("Include combined fuel consumption as an input", value=True,
                             help="Off = design-stage model that only knows engine, class, fuel, make, transmission.")
        res = _train(use_fuel)
        st.caption(f"Trained on {res.n_train:,} vehicles (80%), evaluated on {res.n_test:,} unseen vehicles "
                   "(20%, fixed seed). Always trained on the full dataset, independent of the sidebar filters. "
                   f"Best model chosen by training-split cross-validation: **{res.best_name}**.")
        st.dataframe(res.table.style.format({"CV R² (train)": "{:.3f}", "Test R²": "{:.3f}",
                                             "Test MAE (g/km)": "{:.2f}", "Test RMSE (g/km)": "{:.2f}"}),
                     hide_index=True, width="stretch")
        a, b = st.columns(2)
        pv = {"Actual (g/km)": res.y_test.values, "Predicted (g/km)": res.pred}
        fig = px.scatter(pv, render_mode="svg", x="Actual (g/km)", y="Predicted (g/km)", opacity=0.5,
                         title="Held-out: actual vs predicted")
        lim = [res.y_test.min(), res.y_test.max()]
        fig.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1], line=dict(dash="dash"))
        a.plotly_chart(fig, width="stretch")
        b.plotly_chart(px.histogram(x=res.y_test.values - res.pred, nbins=40,
                                    labels={"x": "Residual (g/km)"}, title="Held-out residuals"),
                       width="stretch")
        st.plotly_chart(px.bar(res.importance.iloc[::-1], x="Importance (drop in R²)", y="Feature",
                               orientation="h", title="Permutation importance (held-out split)"),
                        width="stretch")
        st.caption("The notebook also keeps the `Model` column; it is dropped here because ~2,000 near-unique "
                   "names let a model memorise vehicles instead of learning from specifications.")

    with t_pred:
        use_fuel_p = st.toggle("Use fuel consumption (otherwise design-stage estimate)", value=False,
                               key="pred_fuel")
        res = _train(use_fuel_p)
        c = st.columns(3)
        make = c[0].selectbox("Make", sorted(df["Make"].unique()), index=0)
        vclass = c[1].selectbox("Vehicle class", sorted(df["Vehicle Class"].unique()))
        trans = c[2].selectbox("Transmission", sorted(df["Transmission"].unique()))
        c = st.columns(4)
        fuel = c[0].selectbox("Fuel type", sorted(df["Fuel Type"].unique()),
                              format_func=lambda x: f"{x} ({lab.FUEL_NAMES.get(x, x)})")
        eng = c[1].slider("Engine size (L)", 0.9, 8.4, 2.0, 0.1)
        cyl_v = c[2].select_slider("Cylinders", sorted(df["Cylinders"].unique()), value=4)
        inputs = dict(Make=make, **{"Vehicle Class": vclass}, Transmission=trans,
                      **{"Fuel Type": fuel, lab.ENGINE: eng, "Cylinders": cyl_v})
        if use_fuel_p:
            inputs[lab.FUEL_COMB] = c[3].slider("Combined fuel use (L/100 km)", 3.0, 26.0, 8.5, 0.1)
        pred = lab.predict(res, **inputs)
        mae = float(res.table.loc[res.table["Model"] == res.best_name, "Test MAE (g/km)"].iloc[0])
        st.metric("Predicted CO2", f"{pred:.0f} g/km", help="Model prediction for the vehicle described above.")
        st.caption(f"Typical error on unseen vehicles: about ±{mae:.0f} g/km (held-out MAE, {res.best_name}). "
                   f"Fleet average: {df[lab.TARGET].mean():.0f} g/km.")
