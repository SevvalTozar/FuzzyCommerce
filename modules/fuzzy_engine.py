
import numpy as np
import pandas as pd
import skfuzzy as fuzz

from itertools import product
from functools import lru_cache

# ============================================================
# 1. EVREN VE BULANIK KÜMELER
# ============================================================

UNIVERSE = np.linspace(0, 100, 501)

TERMS = ["Düşük", "Orta", "Yüksek"]

def clip100(value):
    value = float(value)

    if not np.isfinite(value):
        raise ValueError("Giriş değeri sonlu olmalıdır.")

    return float(np.clip(value, 0, 100))


@lru_cache(maxsize=3)
def membership_functions(kind="triangular"):

    x = UNIVERSE

    if kind == "triangular":

        return np.array([
            fuzz.trimf(x, [0, 0, 50]),
            fuzz.trimf(x, [0, 50, 100]),
            fuzz.trimf(x, [50, 100, 100])
        ])

    elif kind == "trapezoidal":

        return np.array([
            fuzz.trapmf(x, [0, 0, 20, 50]),
            fuzz.trapmf(x, [0, 30, 70, 100]),
            fuzz.trapmf(x, [50, 80, 100, 100])
        ])

    elif kind == "gaussian":

        return np.array([
            fuzz.gaussmf(x, 0, 22),
            fuzz.gaussmf(x, 50, 22),
            fuzz.gaussmf(x, 100, 22)
        ])

    raise ValueError("Geçersiz üyelik fonksiyonu.")


def fuzzify(value, kind="triangular"):

    value = clip100(value)

    return np.array([
        fuzz.interp_membership(
            UNIVERSE, mf, value
        )
        for mf in membership_functions(kind)
    ])


# ============================================================
# 2. MODÜL TANIMLARI
# ============================================================

MODULES = {

    "recommendation": {
        "name": "Akıllı Ürün Önerisi",
        "inputs": [
            "Bütçe Uyumu",
            "İlgi Düzeyi",
            "Ürün Kalitesi",
            "Ürün Puanı"
        ],
        "output": "Ürün Uygunluğu"
    },

    "pricing": {
        "name": "Dinamik Fiyatlandırma",
        "inputs": [
            "Ürün Talebi",
            "Stok Azlığı",
            "Rakip Fiyat Avantajı"
        ],
        "output": "Fiyat Değişim Eğilimi"
    },

    "campaign": {
        "name": "Akıllı Kampanya",
        "inputs": [
            "Müşteri Sadakati",
            "Alışveriş Sıklığı",
            "İndirim Hassasiyeti"
        ],
        "output": "İndirim Eğilimi"
    },

    "inventory": {
        "name": "Akıllı Stok Yönetimi",
        "inputs": [
            "Stok Azlığı",
            "Satış Hızı",
            "Tedarik Süresi"
        ],
        "output": "Tedarik Önceliği"
    },

    "risk": {
        "name": "Sipariş Risk Analizi",
        "inputs": [
            "Tutar Anormalliği",
            "Ödeme Denemesi",
            "Hesap Yeniliği",
            "Adres Uyuşmazlığı"
        ],
        "output": "Sipariş Riski"
    }
}


# ============================================================
# 3. UZMAN KURAL POLİTİKALARI
# ============================================================
# Her giriş için:
# 0 = Düşük
# 1 = Orta
# 2 = Yüksek
#
# Kural sonuçları:
# 0 = Çok düşük
# 1 = Düşük
# 2 = Orta
# 3 = Yüksek
# 4 = Çok yüksek
# ============================================================

OUTPUT_TERMS = [
    "Çok Düşük",
    "Düşük",
    "Orta",
    "Yüksek",
    "Çok Yüksek"
]


def rule_consequent(module, levels):

    if module == "recommendation":

        budget, interest, quality, rating = levels

        if budget == 0 and interest == 0:
            return 0

        if budget == 0:
            return 1

        if interest == 0:
            return 1

        if quality == 0 and rating == 0:
            return 1

        if budget == 2 and interest == 2:
            if quality >= 1 and rating >= 1:
                return 4

        if budget + interest + quality + rating >= 6:
            return 3

        return 2


    elif module == "pricing":

        demand, scarcity, competitor = levels

        if demand == 0 and scarcity == 0:
            return 0

        if competitor == 0:
            if demand == 2 and scarcity == 2:
                return 2
            return 1

        if demand == 2 and scarcity == 2:
            return 4

        if demand == 2 and competitor == 2:
            return 4

        if demand + scarcity + competitor >= 4:
            return 3

        if demand + scarcity + competitor <= 2:
            return 1

        return 2


    elif module == "campaign":

        loyalty, frequency, sensitivity = levels

        if sensitivity == 0:
            return 0 if loyalty == 0 else 1

        if sensitivity == 2 and loyalty == 2:
            return 4

        if sensitivity == 2 and frequency == 0:
            return 3

        if loyalty == 2 and frequency == 2:
            return 3

        if loyalty + frequency + sensitivity >= 4:
            return 3

        if loyalty + frequency + sensitivity <= 1:
            return 1

        return 2


    elif module == "inventory":

        scarcity, sales, lead_time = levels

        if scarcity == 0:
            return 1 if sales == 2 else 0

        if scarcity == 2 and sales == 2:
            return 4

        if scarcity == 2 and lead_time == 2:
            return 4

        if scarcity == 2 and sales >= 1:
            return 3

        if scarcity == 1 and sales == 2:
            return 3

        if scarcity + sales + lead_time >= 4:
            return 3

        if sales == 0 and lead_time == 0:
            return 1

        return 2


    elif module == "risk":

        amount, attempts, novelty, address = levels

        if attempts == 2 and address == 2:
            return 4

        if amount == 2 and novelty == 2:
            return 4

        if amount == 2 and attempts == 2:
            return 4

        if address == 2 and novelty == 2:
            return 4

        if amount + attempts + novelty + address >= 5:
            return 3

        if amount + attempts + novelty + address <= 1:
            return 0

        if amount + attempts + novelty + address <= 3:
            return 1

        return 2

    raise ValueError("Geçersiz modül.")


# ============================================================
# 4. KURAL TABANLARININ OLUŞTURULMASI
# ============================================================

@lru_cache(maxsize=5)
def build_rules(module):

    config = MODULES[module]

    rules = []

    for i, levels in enumerate(
        product(
            range(3),
            repeat=len(config["inputs"])
        ),
        start=1
    ):

        consequent = rule_consequent(
            module, levels
        )

        description = " VE ".join([
            f"{name} {TERMS[level]}"
            for name, level in zip(
                config["inputs"], levels
            )
        ])

        rules.append({
            "rule_id": f"R{i:03d}",
            "levels": levels,
            "consequent": consequent,
            "description": (
                f"EĞER {description} İSE "
                f"{config['output']} "
                f"{OUTPUT_TERMS[consequent]}"
            )
        })

    return rules


# ============================================================
# 5. MAMDANI ÇIKIŞ ÜYELİK FONKSİYONLARI
# ============================================================

@lru_cache(maxsize=1)
def output_memberships():

    x = UNIVERSE

    return np.array([
        fuzz.trimf(x, [0, 0, 25]),
        fuzz.trimf(x, [0, 25, 50]),
        fuzz.trimf(x, [25, 50, 75]),
        fuzz.trimf(x, [50, 75, 100]),
        fuzz.trimf(x, [75, 100, 100])
    ])


# ============================================================
# 6. ORTAK BULANIK ÇIKARIM MOTORU
# ============================================================

def infer(
    module,
    values,
    method="mamdani",
    membership="triangular",
    detailed=False
):

    if module not in MODULES:
        raise ValueError("Geçersiz modül.")

    if method not in ["mamdani", "sugeno"]:
        raise ValueError("Geçersiz çıkarım yöntemi.")

    if len(values) != len(MODULES[module]["inputs"]):
        raise ValueError("Giriş sayısı hatalı.")

    values = [clip100(v) for v in values]

    degrees = np.array([
        fuzzify(v, membership)
        for v in values
    ])

    rules = build_rules(module)

    aggregated = np.zeros_like(UNIVERSE)

    weighted_sum = 0.0
    total_strength = 0.0

    active_rules = []

    for rule in rules:

        # AND işlemi: Minimum operatörü
        strength = min([
            degrees[i, level]
            for i, level in enumerate(
                rule["levels"]
            )
        ])

        if strength <= 0:
            continue

        consequent = rule["consequent"]

        if method == "mamdani":

            # Min implication
            clipped = np.minimum(
                strength,
                output_memberships()[consequent]
            )

            # Max aggregation
            aggregated = np.maximum(
                aggregated, clipped
            )

        else:

            # Sıfırıncı dereceden Sugeno
            singleton = consequent * 25.0

            weighted_sum += (
                strength * singleton
            )

            total_strength += strength

        active_rules.append({
            "rule_id": rule["rule_id"],
            "rule": rule["description"],
            "activation": float(strength),
            "output": OUTPUT_TERMS[consequent]
        })

    if not active_rules:
        raise RuntimeError("Aktif bulanık kural yok.")

    if method == "mamdani":

        # Centroid durulaştırma
        score = float(
            fuzz.defuzz(
                UNIVERSE,
                aggregated,
                "centroid"
            )
        )

    else:

        # Ağırlıklı ortalama
        score = weighted_sum / total_strength

    score = clip100(score)

    if not detailed:
        return score

    active_rules.sort(
        key=lambda r: r["activation"],
        reverse=True
    )

    return {
        "module": module,
        "method": method,
        "membership": membership,
        "score": score,
        "inputs": values,
        "degrees": degrees.tolist(),
        "active_rules": active_rules,
        "active_rule_count": len(active_rules),
        "total_rules": len(rules),
        "aggregated": (
            aggregated.tolist()
            if method == "mamdani"
            else None
        )
    }


# ============================================================
# 7. GERÇEK VERİLERİ NORMALİZE ETME
# ============================================================

def recommendation_inputs(customer, item):

    budget_fit = clip100(
        customer["budget"] /
        max(item["price"], 1) * 80
    )

    interest = 15

    if (
        customer["preferred_category"] ==
        item["category"]
    ):
        interest += 55

    if (
        customer["preferred_style"] ==
        item["style"]
    ):
        interest += 30

    return [
        budget_fit,
        clip100(interest),
        clip100(item["quality_score"]),
        clip100(item["rating"] * 20)
    ]


def pricing_inputs(item):

    return [
        clip100(item["demand_score"]),
        clip100(100 - item["stock"] / 150 * 100),
        clip100(
            50 + (
                item["competitor_price"] /
                max(item["price"], 1) - 1
            ) * 200
        )
    ]


def campaign_inputs(customer):

    return [
        clip100(customer["loyalty_score"]),
        clip100(
            customer["purchase_frequency"] / 5 * 100
        ),
        clip100(customer["discount_sensitivity"])
    ]


def inventory_inputs(item):

    daily_sales = float(item["daily_sales"])

    if daily_sales <= 0:
        scarcity = 0

    else:

        coverage = item["stock"] / daily_sales

        scarcity = clip100(
            100 * (1 - coverage / 60)
        )

    return [
        scarcity,
        clip100(daily_sales / 0.8 * 100),
        clip100(item["supplier_days"] / 21 * 100)
    ]


def risk_inputs(order):

    return [
        clip100(
            order["amount_budget_ratio"] / 3 * 100
        ),
        clip100(
            (order["payment_attempts"] - 1) / 4 * 100
        ),
        clip100(
            100 - order["account_age_at_order"]
            / 365 * 100
        ),
        clip100(order["address_mismatch"] * 100)
    ]


# ============================================================
# 8. BULANIK SONUÇLARI İŞ KARARINA DÖNÜŞTÜRME
# ============================================================

def recommendation(
    customer,
    item,
    method="mamdani",
    membership="triangular"
):

    return infer(
        "recommendation",
        recommendation_inputs(customer, item),
        method,
        membership
    )


def dynamic_price(
    item,
    method="mamdani",
    membership="triangular"
):

    score = infer(
        "pricing",
        pricing_inputs(item),
        method,
        membership
    )

    # -%15 ile +%15 hedef fiyat değişimi
    change = (score - 50) * 0.30

    proposed = item["price"] * (
        1 + change / 100
    )

    # En az %10 maliyet üzerine ekleme
    final_price = max(
        proposed,
        item["cost"] * 1.10
    )

    return {
        "score": score,
        "old_price": round(item["price"], 2),
        "new_price": round(final_price, 2),
        "change_percent": round(
            (final_price / item["price"] - 1) * 100,
            2
        )
    }


def campaign_discount(
    customer,
    method="mamdani",
    membership="triangular"
):

    score = infer(
        "campaign",
        campaign_inputs(customer),
        method,
        membership
    )

    return {
        "score": score,
        "discount_percent": round(score * 0.30, 2)
    }


def inventory_decision(
    item,
    method="mamdani",
    membership="triangular"
):

    score = infer(
        "inventory",
        inventory_inputs(item),
        method,
        membership
    )

    daily_sales = float(item["daily_sales"])

    target_days = (
        item["supplier_days"] +
        7 + score / 100 * 30
    )

    quantity = max(
        0,
        int(np.ceil(
            daily_sales * target_days -
            item["stock"]
        ))
    )

    return {
        "score": score,
        "reorder_quantity": quantity,
        "priority": (
            "Acil" if score >= 70
            else "Orta" if score >= 40
            else "Düşük"
        )
    }


def order_risk(
    order,
    method="mamdani",
    membership="triangular"
):

    score = infer(
        "risk",
        risk_inputs(order),
        method,
        membership
    )

    return {
        "score": score,
        "decision": (
            "Manuel inceleme"
            if score >= 70
            else "Ek doğrulama"
            if score >= 40
            else "Düşük risk"
        )
    }


# ============================================================
# 9. KLASİK KARAR YÖNTEMİ - REFERANS
# ============================================================

BASELINE_WEIGHTS = {
    "recommendation": [0.30, 0.35, 0.15, 0.20],
    "pricing": [0.40, 0.35, 0.25],
    "campaign": [0.35, 0.25, 0.40],
    "inventory": [0.45, 0.35, 0.20],
    "risk": [0.30, 0.30, 0.20, 0.20]
}


def classical_score(module, values):

    return float(
        np.dot(
            [clip100(v) for v in values],
            BASELINE_WEIGHTS[module]
        )
    )
