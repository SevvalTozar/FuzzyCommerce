"""Explanations of the existing fuzzy engine; no alternative inference rules."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import fuzzy_engine as fe

FAMILIES = {"triangular": "Üçgen", "trapezoidal": "Yamuk", "gaussian": "Gauss"}
COLORS = ["#2474A6", "#C0782B", "#28856D"]
OUT_COLORS = ["#2474A6", "#6B8CA5", "#C0782B", "#28856D", "#8156A6"]


def active_table(module, result):
    """Connect the engine's exact activations to its rule consequents."""
    lookup = {r["rule_id"]: r for r in fe.build_rules(module)}
    rows = []
    for r in result["active_rules"]:
        rule = lookup[r["rule_id"]]
        # Same zero-order singleton as fuzzy_engine.infer.
        singleton = 25.0 * rule["consequent"]
        strength = r["activation"]
        rows.append({"Kural": r["rule_id"], "Çıktı": r["output"],
                     "w": strength, "z": singleton, "w × z": strength * singleton,
                     "İndeks": rule["consequent"], "Açıklama": r["rule"]})
    return pd.DataFrame(rows)


def mamdani_clips(module, result):
    table = active_table(module, result)
    heights = np.zeros(len(fe.OUTPUT_TERMS))
    for _, r in table.iterrows():
        idx = int(r["İndeks"])
        heights[idx] = max(heights[idx], r["w"])
    return heights, np.minimum(heights[:, None], fe.output_memberships())


def decision_grid(module, method, membership, base, xi, yi, resolution=25):
    axis = np.linspace(0, 100, resolution)
    x, y = np.meshgrid(axis, axis)
    z = np.empty_like(x)
    for iy, ix in np.ndindex(x.shape):
        v = list(base)
        v[xi], v[yi] = x[iy, ix], y[iy, ix]
        z[iy, ix] = fe.infer(module, v, method, membership)
    return x, y, z


@st.cache_data(show_spinner=False, max_entries=64)
def cached_grid(module, method, membership, base, xi, yi):
    return decision_grid(module, method, membership, base, xi, yi)


def plot(fig, key, height=360, **layout):
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=12, r=12, t=35, b=25), **layout)
    st.plotly_chart(fig, use_container_width=True, key=key,
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}})


def membership_figure(kind, name, value):
    fig = go.Figure()
    degrees = fe.fuzzify(value, kind)
    for term, curve, degree, color in zip(fe.TERMS, fe.membership_functions(kind), degrees, COLORS):
        fig.add_trace(go.Scatter(x=fe.UNIVERSE, y=curve, name=term,
                                 mode="lines", line=dict(color=color, width=2.5)))
        fig.add_trace(go.Scatter(x=[value], y=[degree], name=term,
                                 mode="markers", marker=dict(color=color, size=9),
                                 showlegend=False, hovertemplate=term + ": %{y:.4f}<extra></extra>"))
    fig.add_vline(x=value, line_dash="dash", line_color="#505050")
    fig.update_xaxes(title=name, range=[0, 100])
    fig.update_yaxes(title="Üyelik derecesi (μ)", range=[-0.03, 1.06])
    return fig


def render_lab(method, membership):
    st.title("Bulanık Mantık Laboratuvarı")
    st.caption("Canlı çıkarım motoru · 5 modül · 243 uzman kuralı · 3 üyelik ailesi")
    module = st.selectbox("Bulanık mantık modülü", list(fe.MODULES),
                          format_func=lambda x: fe.MODULES[x]["name"], key="lab_module")
    config = fe.MODULES[module]
    names = config["inputs"]
    st.markdown("#### 1. Giriş değerlerini belirle")
    st.caption("Tüm girişler motorun kullandığı 0–100 ölçeğindedir. Sol menüden yöntem ve üyelik ailesini değiştirebilirsin.")
    cols = st.columns(len(names))
    values = [col.slider(name, 0, 100, 50, key=f"lab_{module}_{i}")
              for i, (col, name) in enumerate(zip(cols, names))]
    results = {m: fe.infer(module, values, m, membership, detailed=True)
               for m in ("mamdani", "sugeno")}
    chosen = results[method]
    classical = fe.classical_score(module, values)
    a, b, c, d = st.columns(4)
    a.metric("Mamdani", f"{results['mamdani']['score']:.2f}")
    b.metric("Sugeno", f"{results['sugeno']['score']:.2f}")
    c.metric("Klasik referans", f"{classical:.2f}")
    d.metric("Aktif / toplam kural", f"{chosen['active_rule_count']} / {chosen['total_rules']}")
    st.info(f"Seçili yöntem: {method.capitalize()} · Üyelik: {FAMILIES[membership]} · {config['output']}: {chosen['score']:.2f} / 100")
    t1, t2, t3, t4, t5 = st.tabs(["Üyelik fonksiyonları", "Mamdani", "Sugeno",
                                  "3D karar yüzeyi", "Yöntem karşılaştırması"])

    with t1:
        st.subheader("Girişlerin bulanıklaştırılması")
        variable = st.selectbox("Grafikte incelenecek giriş", names, key=f"lab_variable_{module}")
        value = values[names.index(variable)]
        st.caption("Üç grafik de motorun gerçek giriş üyelik dizilerinden üretilir. Kesikli çizgi seçilen giriş, noktalar ise μ değerleridir.")
        for col, (kind, label) in zip(st.columns(3), FAMILIES.items()):
            with col:
                st.markdown(f"**{label}**" + (" · seçili" if kind == membership else ""))
                plot(membership_figure(kind, variable, value), f"lab_mf_{kind}", 325,
                     legend=dict(orientation="h", y=1.12))
                degrees = fe.fuzzify(value, kind)
                st.caption(" · ".join(f"{name}: {degree:.3f}" for name, degree in zip(fe.TERMS, degrees)))
        st.markdown(f"**Bütün girişlerin üyelik dereceleri — {FAMILIES[membership]}**")
        df = pd.DataFrame(chosen["degrees"], columns=fe.TERMS)
        df.insert(0, "Değer", values)
        df.insert(0, "Giriş", names)
        st.dataframe(df, use_container_width=True, hide_index=True)

    with t2:
        st.subheader("Mamdani · Min–Max ve centroid durulaştırma")
        mam = results["mamdani"]
        heights, clipped = mamdani_clips(module, mam)
        st.caption("AND = minimum, kural çıkarımı = minimum ile kesme, birleştirme = maksimum. Çıkış kümeleri motorun kendi üçgen fonksiyonlarıdır; giriş üyelik ailesinden bağımsızdır.")
        fig = go.Figure()
        for term, curve, cut, color in zip(fe.OUTPUT_TERMS, fe.output_memberships(), clipped, OUT_COLORS):
            fig.add_trace(go.Scatter(x=fe.UNIVERSE, y=curve, name=term + " (tam)",
                                     line=dict(color=color, dash="dot"), opacity=.55))
            fig.add_trace(go.Scatter(x=fe.UNIVERSE, y=cut, name=term + " (kesilmiş)",
                                     line=dict(color=color, width=2), showlegend=True))
        fig.add_trace(go.Scatter(x=fe.UNIVERSE, y=mam["aggregated"], fill="tozeroy",
                                 fillcolor="rgba(35,45,57,.15)", name="Max birleşim",
                                 line=dict(color="#232D39", width=3)))
        fig.add_vline(x=mam["score"], line_color="#B34A37", line_dash="dash",
                      annotation_text=f"Centroid = {mam['score']:.2f}")
        plot(fig, "lab_mamdani", 450, xaxis_title=config["output"],
             yaxis_title="Üyelik derecesi", yaxis_range=[0, 1.08])
        st.latex(r"y^*=\frac{\int y\,\mu_{birleşim}(y)\,dy}{\int\mu_{birleşim}(y)\,dy}")
        st.metric("Motorun centroid sonucu", f"{mam['score']:.4f}")
        st.dataframe(pd.DataFrame({"Çıkış kümesi": fe.OUTPUT_TERMS,
                                   "Maksimum kural aktivasyonu": heights}),
                     hide_index=True, use_container_width=True)

    with t3:
        st.subheader("Sugeno · Sıfırıncı derece kural çıktıları")
        sug = results["sugeno"]
        table = active_table(module, sug)
        total = table["w"].sum()
        weighted = table["w × z"].sum()
        st.caption("Her aktif kural sabit bir z değeri üretir (0, 25, 50, 75 veya 100). Motor w aktivasyonunu minimum operatörüyle hesaplar.")
        grouped = table.groupby("z").agg(w=("w", "sum"), rules=("Kural", "count")).reindex([0.,25.,50.,75.,100.], fill_value=0)
        fig = go.Figure(go.Bar(x=grouped.index, y=grouped["w"], width=8,
                              customdata=grouped["rules"], marker_color=OUT_COLORS,
                              name="Toplam kural ağırlığı",
                              hovertemplate="z=%{x}<br>Σw=%{y:.4f}<br>Kural sayısı=%{customdata}<extra></extra>"))
        fig.add_vline(x=sug["score"], line_color="#B34A37", line_dash="dash",
                      annotation_text=f"Sugeno = {sug['score']:.2f}")
        plot(fig, "lab_sugeno", 380, xaxis=dict(title="Sabit kural çıktısı (z)", tickvals=[0,25,50,75,100], range=[-7,107]),
             yaxis_title="Toplam aktivasyon (Σw)")
        st.latex(r"y^*=\frac{\sum_i w_i z_i}{\sum_i w_i}")
        a, b, c = st.columns(3)
        a.metric("Σ(w × z)", f"{weighted:.4f}")
        b.metric("Σw", f"{total:.4f}")
        c.metric("Ağırlıklı ortalama", f"{sug['score']:.4f}")
        st.dataframe(table.drop(columns="İndeks"), use_container_width=True, hide_index=True)

    with t4:
        st.subheader("3D karar yüzeyi")
        st.caption("Her yüzey noktası gerçek çıkarım motoruyla hesaplanır (25 × 25). X ve Y dışındaki girişler kaydırıcıdaki değerlerinde sabit tutulur.")
        a, b = st.columns(2)
        x_name = a.selectbox("X ekseni", names, key=f"lab_x_{module}")
        y_name = b.selectbox("Y ekseni", [n for n in names if n != x_name], key=f"lab_y_{module}_{x_name}")
        xi, yi = names.index(x_name), names.index(y_name)
        base = tuple(0 if i in (xi, yi) else v for i, v in enumerate(values))
        st.caption("Sabit girişler: " + " · ".join(f"{n}: {v}" for i, (n, v) in enumerate(zip(names, values)) if i not in (xi, yi))
                   + f" · {method.capitalize()} / {FAMILIES[membership]}")
        with st.spinner("Karar yüzeyi hesaplanıyor…"):
            x, y, z = cached_grid(module, method, membership, base, xi, yi)
        fig = go.Figure(go.Surface(x=x, y=y, z=z, colorscale="Viridis", cmin=0, cmax=100,
                                   colorbar=dict(title="Skor"), name="Karar yüzeyi"))
        fig.add_trace(go.Scatter3d(x=[values[xi]], y=[values[yi]], z=[chosen["score"]],
                                  mode="markers", marker=dict(color="#E84833", size=6),
                                  name="Mevcut giriş", hovertemplate="X=%{x}<br>Y=%{y}<br>Skor=%{z:.4f}<extra></extra>"))
        plot(fig, "lab_surface", 560, scene=dict(xaxis=dict(title=x_name, range=[0,100]),
             yaxis=dict(title=y_name, range=[0,100]), zaxis=dict(title=config["output"], range=[0,100])))
        fig2 = go.Figure(go.Contour(x=x[0], y=y[:,0], z=z, colorscale="Viridis", zmin=0,zmax=100,
                                     colorbar=dict(title="Skor")))
        fig2.add_trace(go.Scatter(x=[values[xi]], y=[values[yi]], mode="markers",
                                 marker=dict(color="#E84833", size=12, line=dict(color="white",width=2)),
                                 name="Mevcut giriş"))
        plot(fig2, "lab_contour", 365, xaxis_title=x_name, yaxis_title=y_name)

    with t5:
        st.subheader("Mamdani · Sugeno · Klasik referans")
        st.caption("Aynı giriş değerleriyle altı bulanık çıkarım kombinasyonu hesaplanır. Klasik yöntem bir referanstır; farklar doğruluk ölçümü değildir.")
        rows = []
        for kind, label in FAMILIES.items():
            scores = {m: fe.infer(module, values, m, kind) for m in ("mamdani", "sugeno")}
            rows.append({"Üyelik": label, "Mamdani": scores["mamdani"], "Sugeno": scores["sugeno"],
                         "Klasik": classical, "|M − S|": abs(scores["mamdani"]-scores["sugeno"])})
        comparison = pd.DataFrame(rows)
        fig = go.Figure()
        for column, color in zip(["Mamdani","Sugeno","Klasik"], COLORS):
            fig.add_trace(go.Bar(x=comparison["Üyelik"], y=comparison[column], name=column,
                                 marker_color=color, text=comparison[column].round(2), textposition="auto"))
        plot(fig, "lab_compare", 390, barmode="group", yaxis=dict(title=config["output"], range=[0,105]))
        st.dataframe(comparison.round(4), hide_index=True, use_container_width=True)
        st.download_button("Karşılaştırmayı CSV indir", comparison.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"fuzzy_{module}_comparison.csv", mime="text/csv")

    st.divider()
    st.subheader("2. Kural tabanı ve aktif kurallar")
    rules = active_table(module, chosen)
    fig = go.Figure(go.Bar(x=rules["Kural"].head(12), y=rules["w"].head(12),
                           marker_color="#28856D", text=rules["Çıktı"].head(12), textposition="auto"))
    plot(fig, "lab_active_rules", 320, yaxis=dict(title="Aktivasyon (w)", range=[0,1.08]),
         xaxis_title="En güçlü 12 aktif kural")
    st.dataframe(rules[["Kural","Çıktı","w","Açıklama"]], use_container_width=True, hide_index=True)
    with st.expander(f"Tüm kural tabanını göster ({chosen['total_rules']} kural)"):
        st.dataframe(pd.DataFrame(fe.build_rules(module)), use_container_width=True, hide_index=True)
