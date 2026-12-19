
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "modules"))

import fuzzy_engine as fe

st.set_page_config(
    page_title="FuzzyCommerce",
    page_icon="🛍️",
    layout="wide"
)


st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap'
);

.stApp {
    background: #FAF8F4;
    color: #26231F;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #F0EBE2;
    border-right: 1px solid #E3DCD0;
}

[data-testid="stSidebar"] h1 {
    font-size: 22px;
    letter-spacing: 2px;
}

[data-testid="stSidebar"] label {
    font-size: 14px;
}

.block-container {
    max-width: 1500px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'DM Sans', sans-serif;
    letter-spacing: -0.6px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E8E1D7;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 4px 18px rgba(45,35,20,0.035);
}

[data-testid="stMetricValue"] {
    font-weight: 600;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

.stButton > button {
    border-radius: 7px;
    font-weight: 600;
    min-height: 43px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: #8B7355;
    color: #8B7355;
}

.stButton > button[kind="primary"] {
    background: #26231F;
    color: white;
    border: none;
}

.brand-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 15px;
    padding: 15px 0 24px 0;
    border-bottom: 1px solid #E2DBD0;
    margin-bottom: 25px;
}

.brand-logo {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 28px;
    letter-spacing: 4px;
    font-weight: 600;
}

.brand-small {
    color: #81786C;
    font-size: 12px;
    letter-spacing: 2px;
}

.hero-v2 {
    min-height: 390px;
    border-radius: 16px;
    background-color: #3B342B;
    background-size: cover;
    background-position: center;
    padding: 55px 45px;
    display: flex;
    align-items: center;
    margin-bottom: 28px;
}

.hero-content {
    max-width: 650px;
}

.hero-v2 h1 {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: clamp(34px, 5vw, 65px);
    color: #FFFFFF;
    line-height: 1.15;
    font-weight: 500;
    margin: 15px 0;
}

.hero-v2 p {
    color: #F1EDE6;
    font-size: 16px;
    line-height: 1.8;
}

.hero-tag {
    display: inline-block;
    border: 1px solid #FFFFFF66;
    padding: 7px 15px;
    color: white;
    font-size: 11px;
    letter-spacing: 3px;
    border-radius: 20px;
}

.product-photo {
    height: 260px;
    width: 100%;
    object-fit: cover;
    border-radius: 9px;
    background: #EAE4DA;
}

.product-icon {
    background: #EAE4DA;
    border-radius: 9px;
    text-align: center;
    padding: 70px 15px;
    font-size: 65px;
}

.product-title {
    font-size: 16px;
    font-weight: 600;
    min-height: 45px;
    margin-top: 13px;
}

.product-category {
    font-size: 12px;
    color: #82796E;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.product-price {
    font-size: 23px;
    font-weight: 700;
    color: #26231F;
    margin: 10px 0;
}

.product-stock {
    font-size: 12px;
    color: #6D7563;
}

.product-score {
    background: #F0EADF;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
    margin: 8px 0;
}

.benefit-card {
    text-align: center;
    padding: 20px 10px;
    border: 1px solid #E6DED2;
    background: #FFFFFF;
    border-radius: 10px;
    min-height: 110px;
}

.benefit-card strong {
    display: block;
    margin-bottom: 6px;
}

.benefit-card span {
    font-size: 12px;
    color: #82796E;
}

.admin-header {
    background: #292620;
    color: white;
    padding: 30px;
    border-radius: 14px;
    margin-bottom: 22px;
}

.admin-header h1 {
    color: white;
    font-size: 30px;
    margin: 0 0 10px;
}

.admin-header p {
    color: #D9D1C6;
    margin: 0;
}

@media (max-width: 768px) {

    .hero-v2 {
        min-height: 300px;
        padding: 25px;
    }

    .product-photo {
        height: 220px;
    }

    .brand-logo {
        font-size: 22px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# VERİLER
# ============================================================

@st.cache_data
def load_data():
    return (
        pd.read_csv(ROOT / "data/products.csv"),
        pd.read_csv(ROOT / "data/customers.csv"),
        pd.read_csv(ROOT / "data/orders.csv"),
        pd.read_csv(ROOT / "results/product_decisions.csv"),
        pd.read_csv(ROOT / "results/customer_campaigns.csv"),
        pd.read_csv(ROOT / "results/order_risk_results.csv"),
        pd.read_csv(ROOT / "results/performance_summary.csv"),
        pd.read_csv(ROOT / "results/sensitivity_analysis.csv")
    )

(
    products, customers, orders,
    product_decisions, campaigns,
    risks, performance, sensitivity
) = load_data()

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "demo_orders" not in st.session_state:
    st.session_state.demo_orders = []

ICONS = {
    "Elbise": "👗",
    "Gömlek": "👔",
    "Pantolon": "👖",
    "Ceket": "🧥",
    "Kazak": "🧶",
    "Ayakkabı": "👟",
    "Çanta": "👜",
    "Aksesuar": "⌚"
}

def money(value):
    return f"{value:,.2f} TL"

# ============================================================

import base64
import html

IMAGE_NAMES = {
    "Elbise": "dress.jpg",
    "Gömlek": "shirt.jpg",
    "Pantolon": "pants.jpg",
    "Ceket": "jacket.jpg",
    "Kazak": "sweater.jpg",
    "Ayakkabı": "shoes.jpg",
    "Çanta": "bag.jpg",
    "Aksesuar": "accessory.jpg",
    "hero": "hero.jpg"
}

@st.cache_data
def image_uri(category):

    filename = IMAGE_NAMES.get(category)

    if not filename:
        return None

    path = ROOT / "assets" / "products" / filename

    if not path.exists():
        return None

    encoded = base64.b64encode(
        path.read_bytes()
    ).decode("ascii")

    return "data:image/jpeg;base64," + encoded

def escape(value):
    return html.escape(str(value))



# SOL MENÜ
# ============================================================


st.sidebar.markdown(
    "## FUZZYCOMMERCE"
)

st.sidebar.caption(
    "MODA · TEKNOLOJİ · AKILLI KARARLAR"
)

role = st.sidebar.radio(
    "Görünüm",
    ["Müşteri Mağazası", "Yönetim Paneli"],
    key="view_role"
)

if role == "Müşteri Mağazası":

    page = st.sidebar.radio(
        "Mağaza",
        [
            "Ana Sayfa",
            "Ürün Önerileri",
            "Sepetim",
            "Proje Hakkında"
        ],
        key="customer_page"
    )

else:

    page = st.sidebar.radio(
        "Yönetim Menüsü",
        [
            "Yönetim Paneli",
            "Dinamik Fiyatlandırma",
            "Kampanya Yönetimi",
            "Stok Yönetimi",
            "Sipariş Risk Analizi",
            "Bulanık Mantık Laboratuvarı",
            "Deney Sonuçları",
            "Proje Hakkında"
        ],
        key="admin_page"
    )

st.sidebar.divider()

st.sidebar.caption(
    "Demo görünümü: Gerçek kullanıcı "
    "yetkilendirmesi içermez."
)


customer_id = st.sidebar.selectbox(
    "Demo müşteri",
    customers["customer_id"].tolist()
)

customer = customers[
    customers["customer_id"] == customer_id
].iloc[0]

method = st.sidebar.selectbox(
    "Çıkarım yöntemi",
    ["mamdani", "sugeno"],
    format_func=str.capitalize
)

membership = st.sidebar.selectbox(
    "Üyelik fonksiyonu",
    ["triangular", "trapezoidal", "gaussian"],
    format_func=lambda x: {
        "triangular": "Üçgen",
        "trapezoidal": "Yamuk",
        "gaussian": "Gauss"
    }[x]
)

st.sidebar.info(
    f"Müşteri: {customer_id}\n\n"
    f"Bütçe: {money(customer['budget'])}\n\n"
    f"Tercih: {customer['preferred_category']}"
)

st.sidebar.caption(
    "Sentetik verilerle çalışan akademik demo."
)

# ============================================================
# ÜRÜN KARTI
# ============================================================


def product_card(item, prefix="shop", score=None):

    with st.container(border=True):

        uri = image_uri(item["category"])

        icon = ICONS.get(
            item["category"],
            "🛍️"
        )

        if uri:

            st.markdown(
                f'<img class="product-photo" '
                f'src="{uri}" '
                f'alt="{escape(item["category"])}">',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f'<div class="product-icon">{icon}</div>',
                unsafe_allow_html=True
            )

        st.markdown(
            f'<div class="product-category">'
            f'{escape(item["category"])} · '
            f'{escape(item["style"])}</div>'
            f'<div class="product-title">'
            f'{escape(item["product_name"])}</div>',
            unsafe_allow_html=True
        )

        st.caption(
            f"⭐ {item['rating']:.1f}/5 · "
            f"Kalite {item['quality_score']}/100"
        )

        st.markdown(
            f'<div class="product-price">'
            f'{money(item["price"])}</div>',
            unsafe_allow_html=True
        )

        if int(item["stock"]) == 0:

            st.caption("Tükendi")

        elif int(item["stock"]) <= 10:

            st.warning(
                f"Son {int(item['stock'])} ürün"
            )

        else:

            st.markdown(
                '<div class="product-stock">'
                '✓ Stokta mevcut</div>',
                unsafe_allow_html=True
            )

        if score is not None:

            st.markdown(
                f'<div class="product-score">'
                f'✦ Size uygunluk: {score:.2f}/100'
                f'</div>',
                unsafe_allow_html=True
            )

            st.progress(
                float(np.clip(score / 100, 0, 1))
            )

        pid = item["product_id"]

        current = st.session_state.cart.get(
            pid, 0
        )

        if st.button(
            "Sepete Ekle",
            key=f"{prefix}_{pid}",
            use_container_width=True,
            disabled=current >= int(item["stock"])
        ):

            st.session_state.cart[pid] = current + 1

            st.session_state.pop(
                f"qty_{pid}", None
            )

            st.toast(
                "Ürün sepetinize eklendi."
            )

            st.rerun()


# ============================================================
# AKTİF KURAL GÖSTERİMİ
# ============================================================

def show_rules(module, values):

    result = fe.infer(
        module,
        values,
        method=method,
        membership=membership,
        detailed=True
    )

    a, b, c = st.columns(3)

    a.metric(
        "Bulanık karar skoru",
        f"{result['score']:.2f}"
    )

    b.metric(
        "Aktif kural",
        result["active_rule_count"]
    )

    c.metric(
        "Toplam kural",
        result["total_rules"]
    )

    st.subheader("Bulanıklaştırma")

    degree_df = pd.DataFrame(
        result["degrees"],
        columns=fe.TERMS,
        index=fe.MODULES[module]["inputs"]
    )

    st.dataframe(
        degree_df.round(4),
        use_container_width=True
    )

    st.subheader("Aktif IF–THEN kuralları")

    st.dataframe(
        pd.DataFrame(result["active_rules"]),
        use_container_width=True,
        hide_index=True
    )

    return result

# ============================================================
# 1. ANA SAYFA
# ============================================================


cart_count = sum(
    st.session_state.cart.values()
)

st.markdown(
    f"""
    <div class="brand-top">
        <div>
            <div class="brand-logo">
                FUZZYCOMMERCE
            </div>
            <div class="brand-small">
                INTELLIGENT FASHION
            </div>
        </div>
        <div>
            <span class="brand-small">
                {"MÜŞTERİ MAĞAZASI"
                 if role == "Müşteri Mağazası"
                 else "KARAR DESTEK MERKEZİ"}
            </span>
            &nbsp;&nbsp; 🛍️ {cart_count}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

def navigate_customer(target):

    st.session_state["view_role"] = "Müşteri Mağazası"
    st.session_state["customer_page"] = target

if role == "Müşteri Mağazası":

    nav1, nav2, nav3 = st.columns(3)

    nav1.button(
        "Mağaza",
        key="nav_home",
        on_click=navigate_customer,
        args=("Ana Sayfa",),
        use_container_width=True
    )

    nav2.button(
        "Size Özel",
        key="nav_rec",
        on_click=navigate_customer,
        args=("Ürün Önerileri",),
        use_container_width=True
    )

    nav3.button(
        f"Sepetim ({cart_count})",
        key="nav_cart",
        on_click=navigate_customer,
        args=("Sepetim",),
        use_container_width=True
    )



if page == "Ana Sayfa":

    hero_uri = image_uri("hero")

    background = (
        f"linear-gradient(90deg,"
        f"rgba(25,22,18,.88),"
        f"rgba(25,22,18,.25)),"
        f"url('{hero_uri}')"
        if hero_uri
        else "linear-gradient(120deg,#26231F,#8B7355)"
    )

    st.markdown(
        f"""
        <div class="hero-v2"
             style="background-image:{background}">
            <div class="hero-content">
                <span class="hero-tag">
                    YENİ KOLEKSİYON
                </span>
                <h1>
                    Tarzınızı Keşfedin.
                    <br>Akıllıca Alışveriş Yapın.
                </h1>
                <p>
                    Kişisel tercihlerinize ve bütçenize
                    uyum sağlayan, bulanık mantık
                    destekli alışveriş deneyimi.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    benefits = [
        ("✦", "Kişisel Öneriler",
         "Tarzınıza ve bütçenize uygun"),

        ("◇", "Akıllı Kampanyalar",
         "Müşteriye özel indirimler"),

        ("✓", "Risk Kontrolü",
         "Bulanık mantık destekli"),

        ("♡", "200 Farklı Ürün",
         "8 moda kategorisi")
    ]

    benefit_cols = st.columns(4)

    for col, (icon, title, subtitle) in zip(
        benefit_cols, benefits
    ):

        col.markdown(
            f"""
            <div class="benefit-card">
                <strong>{icon} {title}</strong>
                <span>{subtitle}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    st.subheader("Koleksiyonumuzu Keşfedin")

    st.caption(
        "Ürün fotoğrafları kategori bazlı "
        "temsili görsellerdir."
    )

    a, b, c, d = st.columns([1, 2, 1, 1])

    category = a.selectbox(
        "Kategori",
        ["Tümü"] + sorted(
            products["category"].unique().tolist()
        )
    )

    search = b.text_input(
        "Ürün ara",
        placeholder="Elbise, kazak, ceket..."
    )

    max_price = c.slider(
        "Maksimum fiyat",
        100,
        5000,
        5000
    )

    sort_option = d.selectbox(
        "Sırala",
        [
            "Önerilen",
            "En düşük fiyat",
            "En yüksek fiyat",
            "En yüksek puan"
        ]
    )

    filtered = products[
        products["price"] <= max_price
    ].copy()

    if category != "Tümü":

        filtered = filtered[
            filtered["category"] == category
        ]

    if search:

        filtered = filtered[
            filtered["product_name"].str.contains(
                search,
                case=False,
                regex=False
            )
        ]

    if sort_option == "En düşük fiyat":

        filtered = filtered.sort_values("price")

    elif sort_option == "En yüksek fiyat":

        filtered = filtered.sort_values(
            "price",
            ascending=False
        )

    elif sort_option == "En yüksek puan":

        filtered = filtered.sort_values(
            "rating",
            ascending=False
        )

    else:

        filtered = filtered.sort_values(
            "popularity",
            ascending=False
        )

    st.caption(
        f"{len(filtered)} ürün bulundu."
    )

    if filtered.empty:

        st.info(
            "Aramanıza uygun ürün bulunamadı."
        )

    else:

        page_size = 12

        max_pages = max(
            1,
            int(np.ceil(
                len(filtered) / page_size
            ))
        )

        page_no = st.number_input(
            "Koleksiyon sayfası",
            min_value=1,
            max_value=max_pages,
            value=1,
            key=(
                f"catalog_{category}_{search}_"
                f"{max_price}_{sort_option}"
            )
        )

        visible = filtered.iloc[
            (page_no-1)*page_size:
            page_no*page_size
        ]

        cols = st.columns(4)

        for i, (_, item) in enumerate(
            visible.iterrows()
        ):

            with cols[i % 4]:

                product_card(item)


elif page == "Ürün Önerileri":

    st.title("Size Özel Akıllı Ürün Önerileri")

    a, b, c = st.columns(3)

    a.metric("Bütçe", money(customer["budget"]))
    b.metric("Kategori", customer["preferred_category"])
    c.metric("Stil", customer["preferred_style"])

    @st.cache_data
    def calculate_recommendations(cid, m, mf):

        selected = customers[
            customers["customer_id"] == cid
        ].iloc[0]

        ranked = products[
            products["stock"] > 0
        ].copy()

        ranked["score"] = ranked.apply(
            lambda item: fe.recommendation(
                selected, item, m, mf
            ),
            axis=1
        )

        return ranked.sort_values(
            "score",
            ascending=False
        )

    ranked = calculate_recommendations(
        customer_id, method, membership
    )

    cols = st.columns(4)

    for i, (_, item) in enumerate(
        ranked.head(8).iterrows()
    ):
        with cols[i % 4]:
            product_card(
                item,
                prefix="rec",
                score=item["score"]
            )

    st.subheader("Önerinin açıklaması")

    pid = st.selectbox(
        "İncelenecek ürün",
        ranked["product_id"].tolist(),
        format_func=lambda p: products.loc[
            products["product_id"] == p,
            "product_name"
        ].iloc[0]
    )

    item = products[
        products["product_id"] == pid
    ].iloc[0]

    show_rules(
        "recommendation",
        fe.recommendation_inputs(customer, item)
    )

# ============================================================
# 3. SEPET
# ============================================================

elif page == "Sepetim":

    
    st.title("Alışveriş Sepetim")

    st.caption(
        "Seçtiğiniz ürünleri inceleyin ve "
        "kişiselleştirilmiş kampanyanızı keşfedin."
    )


    if not st.session_state.cart:
        st.info("Sepetiniz şu anda boş.")

    else:

        rows = []

        for pid, quantity in list(
            st.session_state.cart.items()
        ):

            item = products[
                products["product_id"] == pid
            ].iloc[0]

            a, b, c, d = st.columns([3, 1, 2, 1])


            with a:

                uri = image_uri(item["category"])

                if uri:

                    st.markdown(
                        f'<img src="{uri}" '
                        f'style="width:90px;'
                        f'height:110px;'
                        f'object-fit:cover;'
                        f'border-radius:8px;">',
                        unsafe_allow_html=True
                    )

                st.write(item["product_name"])

                st.caption(
                    money(item["price"])
                )


            new_quantity = b.number_input(
                "Adet",
                min_value=1,
                max_value=int(item["stock"]),
                value=quantity,
                key=f"qty_{pid}"
            )

            st.session_state.cart[pid] = new_quantity

            subtotal = item["price"] * new_quantity

            c.write(money(subtotal))

            if d.button("Sil", key=f"remove_{pid}"):
                del st.session_state.cart[pid]
                st.session_state.pop(f"qty_{pid}", None)
                st.rerun()

            rows.append(subtotal)

        total = sum(rows)

        discount = fe.campaign_discount(
            customer, method, membership
        )["discount_percent"]

        final_total = total * (1 - discount / 100)

        a, b, c = st.columns(3)

        a.metric("Ara toplam", money(total))
        b.metric("Akıllı indirim", f"%{discount:.2f}")
        c.metric("Genel toplam", money(final_total))

        st.subheader("Sipariş güvenlik kontrolü")

        attempts = st.slider(
            "Ödeme denemesi", 1, 5, 1
        )

        mismatch = st.checkbox(
            "Adres uyuşmazlığı"
        )

        order = {
            "amount_budget_ratio":
                final_total / customer["budget"],
            "payment_attempts": attempts,
            "account_age_at_order":
                customer["account_age_days"],
            "address_mismatch": int(mismatch)
        }

        risk = fe.order_risk(
            order, method, membership
        )

        st.metric(
            "Sipariş risk skoru",
            f"{risk['score']:.2f}/100"
        )

        st.write("Karar:", risk["decision"])

        if st.button(
            "Demo Siparişi Oluştur",
            type="primary"
        ):

            st.session_state.demo_orders.append({
                "customer_id": customer_id,
                "total": final_total,
                "risk": risk["score"],
                "decision": risk["decision"],
                "items": dict(st.session_state.cart)
            })

            for pid in st.session_state.cart:
                st.session_state.pop(f"qty_{pid}", None)

            st.session_state.cart = {}

            st.success(
                "Demo siparişi oluşturuldu. "
                "Gerçek ödeme alınmadı."
            )

    if st.session_state.demo_orders:

        st.subheader("Oturumdaki demo siparişler")

        st.dataframe(
            pd.DataFrame(st.session_state.demo_orders),
            use_container_width=True
        )

# ============================================================
# 4. YÖNETİM PANELİ
# ============================================================

elif page == "Yönetim Paneli":

    st.markdown("""
    <div class="admin-header">
        <h1>Yönetim ve Karar Destek Merkezi</h1>
        <p>
            FuzzyCommerce · İş zekâsı ve
            bulanık mantık analitiği
        </p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Akıllı modül", 5)
    m2.metric("Bulanık kural", 243)
    m3.metric("Karşılaştırmalı çıkarım", "6.000")
    m4.metric("Duyarlılık senaryosu", 306)

    st.caption(
        "Kayıtlı deney sonuçları: Mamdani + üçgen."
    )

    completed = orders[
        orders["order_status"] == "Tamamlandı"
    ]

    a, b, c, d = st.columns(4)

    a.metric(
        "Sentetik satış",
        money(completed["total_amount"].sum())
    )

    b.metric("Sipariş", len(orders))
    c.metric("Müşteri", len(customers))
    d.metric("Stok", int(products["stock"].sum()))

    a, b, c = st.columns(3)

    a.metric(
        "Ortalama indirim",
        f"%{campaigns['discount_percent'].mean():.2f}"
    )

    b.metric(
        "Acil stok",
        int((product_decisions["priority"] == "Acil").sum())
    )

    c.metric(
        "Manuel inceleme",
        int((risks["decision"] == "Manuel inceleme").sum())
    )

    st.subheader("Sipariş risk dağılımı")

    counts = risks["decision"].value_counts().reset_index()
    counts.columns = ["Karar", "Sipariş"]

    st.plotly_chart(
        px.pie(
            counts,
            names="Karar",
            values="Sipariş",
            hole=0.55
        ),
        use_container_width=True
    )

    st.subheader("Ürün kararları")

    st.dataframe(
        product_decisions,
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# 5. DİNAMİK FİYATLANDIRMA
# ============================================================

elif page == "Dinamik Fiyatlandırma":

    st.title("Dinamik Fiyatlandırma")

    pid = st.selectbox(
        "Ürün seç",
        products["product_id"].tolist(),
        format_func=lambda p: products.loc[
            products["product_id"] == p,
            "product_name"
        ].iloc[0]
    )

    item = products[
        products["product_id"] == pid
    ].iloc[0].copy()

    a, b, c = st.columns(3)

    item["demand_score"] = a.slider(
        "Talep skoru",
        0.0, 100.0,
        float(item["demand_score"])
    )

    item["stock"] = b.slider(
        "Stok miktarı",
        0, 150,
        int(item["stock"])
    )

    item["competitor_price"] = c.number_input(
        "Rakip fiyatı (TL)",
        min_value=1.0,
        value=float(item["competitor_price"])
    )

    decision = fe.dynamic_price(
        item, method, membership
    )

    a, b, c = st.columns(3)

    a.metric(
        "Mevcut fiyat",
        money(decision["old_price"])
    )

    b.metric(
        "Önerilen fiyat",
        money(decision["new_price"])
    )

    c.metric(
        "Fiyat değişimi",
        f"%{decision['change_percent']:.2f}"
    )

    show_rules(
        "pricing",
        fe.pricing_inputs(item)
    )

# ============================================================
# 6. KAMPANYA YÖNETİMİ
# ============================================================

elif page == "Kampanya Yönetimi":

    st.title("Akıllı Kampanya Yönetimi")

    selected = customer.copy()

    a, b, c = st.columns(3)

    selected["loyalty_score"] = a.slider(
        "Müşteri sadakati",
        0.0, 100.0,
        float(customer["loyalty_score"])
    )

    selected["purchase_frequency"] = b.number_input(
        "Aylık alışveriş sıklığı",
        min_value=0.0,
        value=float(customer["purchase_frequency"])
    )

    selected["discount_sensitivity"] = c.slider(
        "İndirim hassasiyeti",
        0, 100,
        int(customer["discount_sensitivity"])
    )

    result = fe.campaign_discount(
        selected, method, membership
    )

    st.metric(
        "Önerilen kampanya indirimi",
        f"%{result['discount_percent']:.2f}"
    )

    show_rules(
        "campaign",
        fe.campaign_inputs(selected)
    )

# ============================================================
# 7. STOK YÖNETİMİ
# ============================================================

elif page == "Stok Yönetimi":

    st.title("Akıllı Stok Yönetimi")

    pid = st.selectbox(
        "Ürün",
        products["product_id"].tolist(),
        format_func=lambda p: products.loc[
            products["product_id"] == p,
            "product_name"
        ].iloc[0]
    )

    item = products[
        products["product_id"] == pid
    ].iloc[0].copy()

    a, b, c = st.columns(3)

    item["stock"] = a.slider(
        "Mevcut stok",
        0, 150,
        int(item["stock"])
    )

    item["daily_sales"] = b.number_input(
        "Günlük satış hızı",
        min_value=0.0,
        value=float(item["daily_sales"]),
        step=0.1
    )

    item["supplier_days"] = c.slider(
        "Tedarik süresi (gün)",
        1, 30,
        int(item["supplier_days"])
    )

    decision = fe.inventory_decision(
        item, method, membership
    )

    a, b = st.columns(2)

    a.metric(
        "Tedarik miktarı",
        decision["reorder_quantity"]
    )

    b.metric(
        "Tedarik önceliği",
        decision["priority"]
    )

    show_rules(
        "inventory",
        fe.inventory_inputs(item)
    )

# ============================================================
# 8. SİPARİŞ RİSK ANALİZİ
# ============================================================

elif page == "Sipariş Risk Analizi":

    st.title("Sipariş Risk Analizi")

    oid = st.selectbox(
        "Sipariş seç",
        orders["order_id"].tolist()
    )

    order = orders[
        orders["order_id"] == oid
    ].iloc[0].copy()

    a, b = st.columns(2)

    order["amount_budget_ratio"] = a.number_input(
        "Sipariş tutarı / bütçe oranı",
        min_value=0.0,
        value=float(order["amount_budget_ratio"])
    )

    order["payment_attempts"] = b.slider(
        "Ödeme denemesi",
        1, 5,
        int(order["payment_attempts"])
    )

    order["account_age_at_order"] = a.number_input(
        "Hesap yaşı (gün)",
        min_value=0,
        value=int(order["account_age_at_order"])
    )

    order["address_mismatch"] = int(
        b.checkbox(
            "Adres uyuşmazlığı",
            value=bool(order["address_mismatch"])
        )
    )

    decision = fe.order_risk(
        order, method, membership
    )

    st.metric(
        "Risk skoru",
        f"{decision['score']:.2f}/100"
    )

    st.write("Önerilen karar:", decision["decision"])

    show_rules(
        "risk",
        fe.risk_inputs(order)
    )

    st.caption(
        "Bu skor doğrulanmış dolandırıcılık "
        "olasılığı değildir."
    )

# ============================================================
# 9. BULANIK MANTIK LABORATUVARI
# ============================================================

elif page == "Bulanık Mantık Laboratuvarı":

    st.title("Bulanık Mantık Laboratuvarı")

    module = st.selectbox(
        "Bulanık mantık modülü",
        list(fe.MODULES.keys()),
        format_func=lambda x: fe.MODULES[x]["name"]
    )

    config = fe.MODULES[module]

    values = []

    cols = st.columns(len(config["inputs"]))

    for i, name in enumerate(config["inputs"]):

        values.append(
            cols[i].slider(
                name,
                0, 100, 50,
                key=f"lab_{module}_{i}"
            )
        )

    result = show_rules(module, values)

    a, b, c = st.columns(3)

    a.metric(
        "Mamdani",
        f"{fe.infer(module, values, 'mamdani', membership):.2f}"
    )

    b.metric(
        "Sugeno",
        f"{fe.infer(module, values, 'sugeno', membership):.2f}"
    )

    c.metric(
        "Klasik",
        f"{fe.classical_score(module, values):.2f}"
    )

    st.subheader("Üyelik fonksiyonları")

    fig = go.Figure()

    for name, curve in zip(
        fe.TERMS,
        fe.membership_functions(membership)
    ):

        fig.add_trace(
            go.Scatter(
                x=fe.UNIVERSE,
                y=curve,
                name=name
            )
        )

    fig.update_layout(
        xaxis_title="Giriş değeri",
        yaxis_title="Üyelik derecesi",
        template="plotly_white"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    if method == "mamdani":

        st.subheader("Centroid durulaştırma")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=fe.UNIVERSE,
                y=result["aggregated"],
                fill="tozeroy",
                name="Birleştirilmiş çıktı"
            )
        )

        fig.add_vline(
            x=result["score"],
            line_dash="dash",
            annotation_text=(
                f"Centroid: {result['score']:.2f}"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("3D karar yüzeyi")

    x_name = st.selectbox(
        "X ekseni",
        config["inputs"]
    )

    y_name = st.selectbox(
        "Y ekseni",
        [
            name for name in config["inputs"]
            if name != x_name
        ]
    )

    @st.cache_data
    def surface(mod, m, mf, base, xi, yi):

        axis = np.linspace(0, 100, 25)

        X, Y = np.meshgrid(axis, axis)

        Z = np.zeros_like(X)

        for i in range(len(axis)):
            for j in range(len(axis)):

                v = list(base)

                v[xi] = X[i, j]
                v[yi] = Y[i, j]

                Z[i, j] = fe.infer(
                    mod, v, m, mf
                )

        return X, Y, Z

    X, Y, Z = surface(
        module, method, membership,
        tuple(values),
        config["inputs"].index(x_name),
        config["inputs"].index(y_name)
    )

    fig = go.Figure(
        go.Surface(
            x=X, y=Y, z=Z,
            colorscale="Viridis",
            cmin=0, cmax=100
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis_title=x_name,
            yaxis_title=y_name,
            zaxis_title=config["output"],
            zaxis=dict(range=[0, 100])
        ),
        height=600
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    with st.expander("Tüm kural tabanını göster"):

        st.dataframe(
            pd.DataFrame(fe.build_rules(module)),
            use_container_width=True
        )

# ============================================================
# 10. DENEY SONUÇLARI
# ============================================================

elif page == "Deney Sonuçları":

    st.title("Karşılaştırmalı Deney Sonuçları")

    a, b, c = st.columns(3)

    a.metric(
        "Çıkarım sayısı",
        int(performance["sample_count"].sum())
    )

    b.metric(
        "Duyarlılık senaryosu",
        len(sensitivity)
    )

    c.metric("Kural sayısı", 243)

    st.subheader("Performans tablosu")

    st.dataframe(
        performance.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Yöntemlerin karar skorları")

    subset = performance[
        performance["membership"] == membership
    ]

    fig = px.bar(
        subset,
        x="module_name",
        y="mean_score",
        color="method",
        barmode="group"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.subheader("İşlem süreleri")

    timing = performance.groupby(
        "method"
    )["mean_inference_ms"].mean()

    st.dataframe(
        timing.to_frame("Ortalama süre (ms)")
    )

    st.subheader("Duyarlılık analizi")

    st.dataframe(
        sensitivity,
        use_container_width=True
    )

    st.download_button(
        "Deney sonuçlarını CSV olarak al",
        data=(
            ROOT / "results/experiment_results.csv"
        ).read_bytes(),
        file_name="experiment_results.csv",
        mime="text/csv"
    )

# ============================================================
# 11. PROJE HAKKINDA
# ============================================================

elif page == "Proje Hakkında":

    st.title("FuzzyCommerce Hakkında")

    st.markdown("""
    ### Çok Katmanlı Bulanık Mantık Tabanlı
    Akıllı E-Ticaret ve Karar Destek Platformu

    Bu proje, e-ticaret süreçlerinde belirsizlik
    içeren kararların bulanık mantık yöntemleriyle
    modellenmesini amaçlamaktadır.

    **Kullanılan teknolojiler**

    - Python
    - Streamlit
    - Scikit-Fuzzy
    - NumPy ve Pandas
    - Plotly

    **Bulanık mantık yöntemleri**

    - Mamdani Min–Max çıkarımı
    - Centroid durulaştırma
    - Sıfırıncı dereceden Sugeno
    - Üçgen, yamuk ve Gauss üyelik fonksiyonları
    - 243 IF–THEN kuralı

    **Veri seti**

    - 200 sentetik ürün
    - 500 sentetik müşteri
    - 5.000 sentetik sipariş

    **Sınırlılıklar**

    Veriler sentetiktir. Sistem gerçek ödeme,
    kimlik doğrulama veya kalıcı sipariş kaydı
    içermez. Risk skorları gerçek dolandırıcılık
    olasılığı değildir. Bazı modüllerde monotonluk
    ihlalleri gözlemlenmiştir.
    """)

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:25px 10px;
    color:#81786C;
    font-size:12px;
">
    <strong style="letter-spacing:3px;">
        FUZZYCOMMERCE
    </strong>
    <p>
        Intelligent Fashion & Decision Support
    </p>
    <p>
        Bulanık Mantık Dersi · Akademik Proje
        · 2026
    </p>
    <p>
        Sentetik veriler · Temsili ürün görselleri
        · Gerçek ödeme alınmaz
    </p>
</div>
""", unsafe_allow_html=True)
