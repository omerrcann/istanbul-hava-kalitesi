"""İstanbul Hava Kalitesi dashboard. Run with `streamlit run streamlit_app.py`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from hava import analysis as an
from hava import forecast as fc

DATA = Path(__file__).with_name("data")
PINK, GREY, GREEN, PURPLE = "#d9558b", "#7d8597", "#2e9e6b", "#9b5de5"


def thousands(n: float) -> str:
    return f"{int(n):,}".replace(",", ".")


def pct_tr(v: float) -> str:
    """Turkish percent style: -29 -> '-%29', 12 -> '+%12'."""
    return f"{'-' if v < 0 else '+'}%{abs(v):.0f}"

st.set_page_config(page_title="İstanbul Hava Kalitesi", page_icon="🌫️", layout="wide")


@st.cache_data
def load():
    stations = pd.read_parquet(DATA / "stations.parquet")
    daily = pd.read_parquet(DATA / "daily.parquet")
    weather = pd.read_parquet(DATA / "weather_daily.parquet")
    profiles = pd.read_parquet(DATA / "hourly_profiles.parquet")
    qc = pd.read_parquet(DATA / "quality_report.parquet")
    return stations, daily, weather, profiles, qc


@st.cache_data
def city_series(pollutant: str) -> pd.Series:
    stations, daily, *_ = load()
    return an.city_daily(daily, an.good_stations(stations, pollutant), pollutant)


@st.cache_data
def weather_frame(pollutant: str) -> pd.DataFrame:
    return an.merge_weather(city_series(pollutant), load()[2])


@st.cache_data
def weather_table(pollutant: str) -> pd.DataFrame:
    return an.weather_model(weather_frame(pollutant), pollutant)[1]


@st.cache_data
def lockdown(pollutant: str, name: str):
    r = an.lockdown_effect(weather_frame(pollutant), pollutant, name)
    return r


@st.cache_data
def forecast_report():
    feats = fc.make_features(city_series("pm10"), city_series("no2"), load()[2])
    return fc.evaluate(feats)


stations, daily, weather, profiles, qc = load()
names = stations.set_index("station_id")["name"]
first, last = daily["date"].min(), daily["date"].max()

st.title("İstanbul Hava Kalitesi")
st.write(
    f"İBB'nin açık verisinden İstanbul'daki 10 ölçüm istasyonunun **{first:%d.%m.%Y} – {last:%d.%m.%Y}** arasındaki "
    "saatlik ölçümlerini topladım. Hangi semtlerde hava daha kirli, kirlilik gün ve mevsim içinde nasıl değişiyor, "
    "hava durumu ne kadar etkili ve pandemi kapanmalarında ne oldu, bunlara baktım."
)

with st.sidebar:
    pollutant = st.radio("Kirletici", ["pm10", "no2"], format_func=lambda p: {"pm10": "PM10 (partikül madde)", "no2": "NO₂ (azot dioksit)"}[p])
    st.caption(
        "**PM10:** 10 mikrondan küçük toz ve partiküller. Trafik, ısınma, inşaat ve toz taşınımından gelir.\n\n"
        "**NO₂:** Çoğunlukla motorlu taşıtların egzozundan çıkar, trafiğin iyi bir göstergesidir."
    )
    st.divider()
    st.caption("Kaynak: [İBB Açık Veri](https://data.ibb.gov.tr) (hava kalitesi), [Open-Meteo](https://open-meteo.com) (hava durumu, ERA5).")

label = an.LABELS[pollutant]
who = an.WHO_DAILY.get(pollutant)
city = city_series(pollutant)

tabs = st.tabs(["Genel bakış", "Zaman", "Hava durumu", "Pandemi kapanmaları", "Yarın için tahmin", "Veri hakkında"])

# --- Genel bakış ------------------------------------------------------------------------------
with tabs[0]:
    rank = an.station_ranking(daily, stations, pollutant)
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Ortalama {label} (µg/m³)", f"{city.mean():.1f}", border=True, help="Şehir geneli günlük değerlerin tüm dönem ortalaması")
    if who:
        c2.metric("DSÖ sınırını aşan gün", f"%{(city > who).mean() * 100:.0f}", border=True, help=f"Şehir geneli günlük değerin DSÖ günlük önerisini ({who} µg/m³) aştığı günlerin oranı")
    last_year = city[city.index.year == last.year - 1]
    if pollutant in an.WHO_ANNUAL and len(last_year):
        c3.metric(f"{last.year - 1} ortalaması", f"{last_year.mean():.1f}", delta=f"DSÖ önerisi: {an.WHO_ANNUAL[pollutant]}", delta_color="off", delta_arrow="off", border=True)

    left, right = st.container(), st.container()
    with left:
        st.subheader("İstasyonlar")
        # scatter_geo draws with SVG, so it works in every browser (tile maps need WebGL2).
        fig = px.scatter_geo(
            rank, lat="lat", lon="lon", size="mean", color="mean", hover_name="name", text="name",
            hover_data={"district": True, "mean": ":.1f", "lat": False, "lon": False, "name": False},
            color_continuous_scale="RdPu", size_max=18, height=480,
            labels={"mean": f"Ort. {label}", "district": "İlçe"},
        )
        fig.update_traces(textposition="top center", textfont=dict(size=10), marker=dict(line=dict(width=0.5, color="white")))
        fig.update_geos(
            resolution=50, showland=True, landcolor="#f3f1ee", showocean=True, oceancolor="#dfe9f2",
            showlakes=True, lakecolor="#dfe9f2", showcountries=False, coastlinecolor="#b8c4cf",
            lataxis_range=[40.78, 41.32], lonaxis_range=[28.45, 29.45], projection_type="mercator",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(thickness=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Ortalamaya göre sıralama")
        fig = px.bar(rank.sort_values("mean"), x="mean", y="name", orientation="h", color_discrete_sequence=[PINK], labels={"mean": f"Ortalama {label} (µg/m³)", "name": ""}, height=380)
        if who:
            fig.add_vline(x=who, line_dash="dash", line_color=GREY, annotation_text=f"DSÖ günlük {who}")
        fig.update_layout(margin=dict(l=0, r=10, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    if who:
        st.subheader(f"Yıllara göre DSÖ sınırının aşıldığı gün sayısı ({label} > {who} µg/m³)")
        ex = an.yearly_exceedance(daily, stations, pollutant, who)
        pivot = ex.pivot(index="name", columns="year", values="exceed_days")
        fig = px.imshow(pivot, text_auto=True, color_continuous_scale="RdPu", aspect="auto", labels={"color": "gün", "x": "", "y": ""})
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Boş hücre: o yıl verilerin %75'inden azı geçerli olduğu için hesaplanmadı.")
        if pollutant == "pm10":
            st.caption(f"Türkiye ve AB mevzuatında PM10 için günlük sınır {an.LIMIT_DAILY_PM10} µg/m³ ve bu sınır yılda en fazla {an.LIMIT_DAYS_PM10} gün aşılabiliyor. DSÖ önerisi daha sıkı.")

# --- Zaman ------------------------------------------------------------------------------------
with tabs[1]:
    sel = st.multiselect("Karşılaştırmak için istasyon seç", names.sort_values().tolist(), default=[], placeholder="Sadece şehir geneli")
    roll = city.rolling(30, min_periods=20).mean()
    fig = go.Figure()
    fig.add_scatter(x=city.index, y=city, mode="lines", line=dict(color=PINK, width=0.6), opacity=0.35, name="Şehir geneli (günlük)")
    fig.add_scatter(x=roll.index, y=roll, mode="lines", line=dict(color=PINK, width=2.5), name="Şehir geneli (30 günlük ort.)")
    for name in sel:
        sid = names[names == name].index[0]
        s = daily[daily["station_id"] == sid].set_index("date")[pollutant].asfreq("D").rolling(30, min_periods=20).mean()
        fig.add_scatter(x=s.index, y=s, mode="lines", name=f"{name} (30 günlük ort.)")
    if who:
        fig.add_hline(y=who, line_dash="dash", line_color=GREY, annotation_text=f"DSÖ günlük {who}")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=f"{label} (µg/m³)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Aylara göre")
        m = an.monthly_cycle(city)
        fig = go.Figure(go.Bar(x=m["month"], y=m["mean"], marker_color=PINK, error_y=dict(type="data", symmetric=False, array=m["upper"] - m["mean"], arrayminus=m["mean"] - m["lower"], color=GREY)))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=f"{label} (µg/m³)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Hata çubukları %95 güven aralığı. Ardışık günler birbirine çok benzediği için aralık, her yılın aylık ortalaması tek gözlem sayılarak hesaplandı.")
    with c2:
        st.subheader("Haftanın günlerine göre")
        w = an.weekday_cycle(city)
        fig = go.Figure(go.Bar(x=w["day"], y=w["pct_vs_week"], marker_color=[PINK if v < 0 else GREY for v in w["pct_vs_week"]], error_y=dict(type="data", array=1.96 * w["se"], color=GREY)))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Haftanın ortalamasına göre fark (%)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Her gün kendi haftasının ortalamasıyla kıyaslandı, böylece mevsim ve uzun dönem değişimler birbirini götürüyor.")

    st.subheader("Gün içinde")
    p = profiles.merge(stations[["station_id", "name"]], on="station_id")
    p = p[p["station_id"].isin(an.good_stations(stations, pollutant))]
    prof = p.groupby(["day_type", "hour"])[pollutant].median().reset_index()
    fig = px.line(prof, x="hour", y=pollutant, color="day_type", markers=True, color_discrete_map={"hafta içi": PINK, "hafta sonu": PURPLE}, labels={"hour": "Saat", pollutant: f"{label} (µg/m³)", "day_type": ""})
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(dtick=2))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("İstasyonların saatlik ortalamalarının medyanı. NO₂'de sabah ve akşam trafik saatlerinde iki tepe ve hafta sonu daha düşük bir sabah tepesi görülmesi bekleniyor.")

# --- Hava durumu --------------------------------------------------------------------------------
with tabs[2]:
    df = weather_frame(pollutant)
    st.write(
        "Kirlilik sadece ne kadar kirletici salındığına değil, havanın onu ne kadar dağıttığına da bağlı. "
        "Rüzgâr ve yağmur kirliliği dağıtır. Sınır tabaka yüksekliği ise kirleticilerin karışabildiği hava katmanının kalınlığıdır. "
        "Bu katman alçaldığında (özellikle kış gecelerinde, inversiyon) kirlilik yere yakın birikir."
    )
    vars_ = {"wind": "Rüzgâr hızı (km/s)", "blh": "Sınır tabaka yüksekliği (m)", "precip": "Günlük yağış (mm)", "temp": "Sıcaklık (°C)"}
    cols = st.columns(2)
    for i, (var, title) in enumerate(vars_.items()):
        b = an.binned_effect(df[df["precip"] > 0] if var == "precip" else df, pollutant, var)
        fig = go.Figure()
        fig.add_scatter(x=b["x"], y=b["q75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=b["x"], y=b["q25"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(217,85,139,0.18)", name="çeyrekler arası")
        fig.add_scatter(x=b["x"], y=b["median"], mode="lines+markers", line=dict(color=PINK, width=2.5), name="medyan")
        fig.update_layout(title=title + (" (yağışlı günler)" if var == "precip" else ""), height=280, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=label, showlegend=False)
        cols[i % 2].plotly_chart(fig, use_container_width=True)

    st.subheader("Hepsi bir arada: regresyon modeli")
    st.write(
        f"Yukarıdaki grafikler değişkenleri tek tek gösteriyor, ama bunlar birbirine bağlı (ör. kışın hem sıcaklık hem sınır tabaka düşük). "
        f"Etkileri ayırmak için log({label}) değerini hava durumu, ay ve haftanın günüyle birlikte modelledim. "
        "Günlük veriler birbirine bağımlı olduğu için standart hatalar Newey–West yöntemiyle düzeltildi."
    )
    t = weather_table(pollutant)
    st.dataframe(
        t,
        hide_index=True,
        use_container_width=True,
        column_config={
            "term": "Değişken",
            "change": "Değişim",
            "effect_pct": st.column_config.NumberColumn(f"{label} üzerindeki etki (%)", format="%.1f"),
            "lower_pct": st.column_config.NumberColumn("Alt sınır", format="%.1f"),
            "upper_pct": st.column_config.NumberColumn("Üst sınır", format="%.1f"),
            "p_value": st.column_config.NumberColumn("p", format="%.4f"),
        },
    )
    st.caption("Örnek okuma: \"Rüzgâr hızı, +1 km/s, −2.0\" → diğer koşullar aynıyken rüzgâr 1 km/s arttığında kirlilik ortalama %2 azalıyor. Alt ve üst sınır %95 güven aralığı.")

# --- Pandemi ----------------------------------------------------------------------------------
with tabs[3]:
    st.write(
        "2020 baharındaki kısıtlamalar ve 2021'deki tam kapanma, trafiğin aniden azaldığı bir tür doğal deney. "
        "Ama kirliliği karşılaştırırken dikkat etmek gerekiyor: o günlerin havası rüzgârlı ya da yağışlı olduysa düşüşün bir kısmı havadan gelir. "
        "Bunu ayırmak için 2022 sonrası normal yıllarda hava durumu, mevsim ve haftanın gününden kirliliği tahmin eden bir model kurdum. "
        "Sonra bu modelle kapanma günlerinin **normal şartlarda** ne olacağını tahmin edip gerçek ölçümlerle karşılaştırdım."
    )
    if pollutant == "pm10":
        st.info("PM10'a toz taşınımı, inşaat ve ısınma gibi trafik dışı kaynaklar da karışıyor. Trafikteki değişimi görmek için kenar çubuğundan **NO₂**'yi seçmek daha anlamlı.", icon="💡")
    name = st.radio("Dönem", list(an.LOCKDOWNS), horizontal=True)
    r = lockdown(pollutant, name)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric(f"{label} değişimi", pct_tr(r.effect_pct), border=True, help="Hava durumu, mevsim ve haftanın günü etkisi çıkarıldıktan sonra kalan fark")
        st.caption(f"%95 aralık: {pct_tr(r.lower_pct)} ile {pct_tr(r.upper_pct)} arası · {r.n_days} gün")
        if r.upper_pct < 0:
            st.success("Aralığın tamamı sıfırın altında: bu dönemde kirlilik, havanın açıklayabileceğinden belirgin şekilde düşük.")
        elif r.lower_pct > 0:
            st.warning("Aralığın tamamı sıfırın üstünde: kirlilik beklenenden yüksek.")
        else:
            st.info("Aralık sıfırı içeriyor: bu dönem için hava durumundan bağımsız net bir değişim söylenemiyor.")
    with c2:
        obs = r.observed.rolling(7, center=True, min_periods=4).mean()
        exp_ = r.expected.rolling(7, center=True, min_periods=4).mean()
        fig = go.Figure()
        fig.add_scatter(x=exp_.index, y=exp_, mode="lines", line=dict(color=GREY, dash="dash", width=2), name="Normal şartlarda beklenen")
        fig.add_scatter(x=obs.index, y=obs, mode="lines", line=dict(color=PINK, width=2.5), name="Ölçülen")
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=f"{label} (µg/m³, 7 günlük ort.)", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Bu yöntem güvenilir mi? Plasebo kontrolü"):
        st.write(
            "Aynı takvim aralığını normal yıllarda da denedim (her seferinde o yılı modelin eğitiminden çıkararak). "
            "Gerçek bir kapanma olmadığı için bu \"plasebo\" etkilerin sıfıra yakın çıkması gerekiyor. Plasebo etkilerin ne kadar dağıldığı, "
            "güven aralığının genişliğine de katıldı."
        )
        st.dataframe(r.placebo.rename(columns={"year": "Yıl", "effect_pct": "Plasebo etki (%)", "n_days": "Gün"}), hide_index=True)

# --- Tahmin ----------------------------------------------------------------------------------
with tabs[4]:
    rep = forecast_report()
    st.write(
        "Yarının şehir geneli ortalama PM10 değerini tahmin etmeye çalıştım. Bir modeli değerlendirmenin dürüst yolu onu basit yöntemlerle kıyaslamak: "
        "**\"yarın bugünle aynı olur\"** (persistence) ve **\"o ayın ortalaması kadar olur\"** (klimatoloji). "
        f"Modeller {rep.train_period[0]} – {rep.train_period[1]} verisiyle eğitildi ve hiç görmedikleri {rep.test_period[0]} – {rep.test_period[1]} döneminde test edildi."
    )
    st.dataframe(
        rep.metrics,
        hide_index=True,
        use_container_width=True,
        column_config={
            "model": "Model",
            "MAE": st.column_config.NumberColumn("Ortalama mutlak hata (µg/m³)", format="%.2f"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.2f"),
            "yakalama_orani": st.column_config.NumberColumn("DSÖ aşımını yakalama", format="percent"),
            "isabet_orani": st.column_config.NumberColumn("Uyarı isabeti", format="percent"),
            "persistence'a_gore_iyilesme_%": st.column_config.NumberColumn("Persistence'a göre iyileşme (%)", format="%.1f"),
        },
    )
    st.caption(
        "Yakalama: PM10'un gerçekten 45 µg/m³'ü aştığı günlerin kaçında model önceden uyardı. İsabet: modelin uyardığı günlerin kaçında gerçekten aşım oldu. "
        "Not: Yarının hava durumu olarak gerçekleşen değerler kullanıldı (kusursuz hava tahmini varsayımı), bu yüzden gerçek hayattaki hata biraz daha yüksek olur."
    )
    pr = rep.predictions
    fig = go.Figure()
    fig.add_scatter(x=pr.index, y=pr["actual"], mode="lines", line=dict(color=GREY, width=1.5), name="Gerçekleşen")
    fig.add_scatter(x=pr.index, y=pr["Gradient boosting"], mode="lines", line=dict(color=PINK, width=1.5), name="Gradient boosting")
    fig.add_hline(y=45, line_dash="dash", line_color=GREY, annotation_text="DSÖ 45")
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="PM10 (µg/m³)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Model en çok neye bakıyor?")
    imp = rep.importance.head(10).iloc[::-1]
    fig = px.bar(imp, x="importance", y="label", orientation="h", error_x="std", color_discrete_sequence=[PINK], labels={"importance": "Permütasyon önemi", "label": ""})
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Bir değişkenin değerleri karıştırıldığında test hatası ne kadar artıyorsa o kadar önemli.")

# --- Veri hakkında ---------------------------------------------------------------------------
with tabs[5]:
    st.write(
        "**Kaynaklar.** Hava kalitesi ölçümleri İBB Açık Veri Portalı'nın hava kalitesi servisinden (İBB Açık Veri Lisansı), "
        "hava durumu Open-Meteo'nun ERA5 arşivinden (CC BY 4.0) alındı. Hava durumu için şehir merkezinden tek bir nokta kullanıldı. "
        "Open-Meteo'da 2024'ün ilk altı ayı için sınır tabaka yüksekliği verisi yok; hava durumu modelleri ve tahmin bu günleri dışarıda bırakıyor."
    )
    st.write(
        "**Temizleme.** Negatif ya da fiziksel olarak imkânsız değerler ve 6 saat boyunca hiç değişmeyen (takılı kalmış sensör) ölçümler çıkarıldı. "
        "Günlük ortalama, 24 saatin en az 18'i geçerliyse hesaplandı. Şehir geneli değer, o gün ölçüm yapan istasyonların medyanı."
    )
    cov = stations[["name", "district", "coverage_pm10", "coverage_no2"]].sort_values("name")
    st.dataframe(
        cov,
        hide_index=True,
        use_container_width=True,
        column_config={
            "name": "İstasyon",
            "district": "İlçe",
            "coverage_pm10": st.column_config.ProgressColumn("PM10 geçerli gün", format="percent", min_value=0, max_value=1),
            "coverage_no2": st.column_config.ProgressColumn("NO₂ geçerli gün", format="percent", min_value=0, max_value=1),
        },
    )
    q = qc[qc["pollutant"].isin(["pm10", "no2"])].merge(stations[["station_id", "name"]], on="station_id")
    q = q.groupby("pollutant")[["out_of_range", "flatline", "valid_hours", "total_hours"]].sum()
    st.caption(
        " · ".join(
            f"{an.LABELS[p]}: {thousands(r.valid_hours)} geçerli saat, {thousands(r.out_of_range)} aralık dışı ve {thousands(r.flatline)} takılı sensör ölçümü çıkarıldı"
            for p, r in q.iterrows()
        )
    )
