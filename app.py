import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


st.set_page_config(
    page_title="Simulador SRP — Diseño de Bombeo Mecánico",
    page_icon="🛢️",
    layout="wide",
)

CODIGOS_VARILLA_IN: Dict[str, float] = {
    "5": 5.0 / 8.0,
    "6": 6.0 / 8.0,
    "7": 7.0 / 8.0,
    "8": 8.0 / 8.0,
    "9": 9.0 / 8.0,
}

PESO_VARILLA_LB_FT: Dict[str, float] = {
    "5": 1.22,
    "6": 1.63,
    "7": 2.22,
    "8": 2.88,
    "9": 3.64,
}

# Catálogo ampliado (Nombre, Carga máx vástago [lb], Torque máx [in-lb], Carrera máx [in], Factor torque)
UNIDADES_CATALOGO: List[Tuple[str, float, float, float, float]] = [
    ("C-114D-119-64 (Convencional)", 11900, 114000, 64, 0.48),
    ("C-160D-173-86 (Convencional)", 17300, 160000, 86, 0.48),
    ("A-160D-173-86 (Air Balanced)", 17300, 160000, 86, 0.42),
    ("M-228D-213-100 (Mark II)", 21300, 228000, 100, 0.36),
    ("C-228D-213-100 (Convencional)", 21300, 228000, 100, 0.48),
    ("A-228D-246-120 (Air Balanced)", 24600, 228000, 120, 0.42),
    ("M-320D-256-120 (Mark II)", 25600, 320000, 120, 0.36),
    ("C-320D-256-120 (Convencional)", 25600, 320000, 120, 0.48),
    ("A-456D-305-144 (Air Balanced)", 30500, 456000, 144, 0.42),
    ("M-456D-305-144 (Mark II)", 30500, 456000, 144, 0.36),
    ("C-456D-305-144 (Convencional)", 30500, 456000, 144, 0.48),
    ("M-640D-365-168 (Mark II)", 36500, 640000, 168, 0.36),
    ("C-640D-365-168 (Convencional)", 36500, 640000, 168, 0.48),
]


@dataclass
class DatosPozo:
    unidad_sistema: str
    tipo_unidad: str
    config_varillas: str
    fraccion_tramo_superior: float
    profundidad_bomba_ft: float
    nivel_dinamico_ft: float
    gravedad_especifica_liq: float
    resistencia_traccion_psi: float
    factor_servicio: float
    diametro_bomba_in: float
    carrera_superficie_in: float
    spm: float
    eficiencia_volumetrica: float


def parsear_config_varillas(config: str) -> List[Tuple[str, float, float]]:
    limpio = "".join(ch for ch in config.strip() if ch in CODIGOS_VARILLA_IN)
    if len(limpio) >= 2:
        codigos = [limpio[0], limpio[1]]
    elif len(limpio) == 1:
        codigos = [limpio[0]]
    else:
        codigos = ["7", "6"]
    return [(c, CODIGOS_VARILLA_IN[c], PESO_VARILLA_LB_FT[c]) for c in codigos]


def factor_por_tipo_unidad(tipo: str) -> float:
    if "Mark II" in tipo:
        return 0.36
    if "Air Balanced" in tipo:
        return 0.42
    return 0.48


def generar_carta_cuadrada(
    carrera_in: float,
    pprl_lb: float,
    mprl_lb: float,
    eficiencia_vol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n_puntos = 240
    s = np.linspace(0.0, 1.0, n_puntos + 1)
    pos_in = (carrera_in / 2.0) * (1.0 - np.cos(2.0 * np.pi * s))
    rango = max(pprl_lb - mprl_lb, 0.0)
    retraso = np.clip((1.0 - eficiencia_vol) * 0.14, 0.0, 0.14)

    carga_lb = np.empty_like(s)
    for idx, u in enumerate(s):
        if u <= 0.5:
            x = u / 0.5
            trans_up = 1.0 / (1.0 + math.exp(-26.0 * (x - (0.08 + retraso))))
            carga_lb[idx] = mprl_lb + rango * trans_up
        else:
            x = (u - 0.5) / 0.5
            trans_down = 1.0 / (1.0 + math.exp(24.0 * (x - 0.86)))
            carga_lb[idx] = mprl_lb + rango * trans_down
    carga_lb[-1] = carga_lb[0]
    return pos_in, carga_lb


def calcular_bombeo_mecanico(d: DatosPozo) -> Dict:
    tramos_cfg = parsear_config_varillas(d.config_varillas)
    fracs = [d.fraccion_tramo_superior, max(0.05, 1.0 - d.fraccion_tramo_superior)] if len(tramos_cfg) == 2 else [1.0]

    factor_flotacion = max(0.5, 1.0 - 0.128 * d.gravedad_especifica_liq)
    tramos_info = []
    peso_total_flotado_lb = 0.0
    estiramiento_varillas_in = 0.0
    e_acero_psi = 30_000_000.0  # Módulo de Young del acero [psi]

    # Carga de fluido [lb] y sumergencia [ft]
    f_fluid_lb = 0.34 * d.nivel_dinamico_ft * (d.diametro_bomba_in ** 2) * d.gravedad_especifica_liq
    sumergencia_ft = max(0.0, d.profundidad_bomba_ft - d.nivel_dinamico_ft)

    for (cod, diam_in, peso_lb_ft), frac in zip(tramos_cfg, fracs):
        long_ft = d.profundidad_bomba_ft * frac
        area_in2 = math.pi * ((diam_in / 2.0) ** 2)
        peso_flot_lb = long_ft * peso_lb_ft * factor_flotacion
        # Estiramiento elástico por carga de fluido: ΔL = (Fo * L_in) / (E * A)
        estiramiento_varillas_in += (f_fluid_lb * (long_ft * 12.0)) / (e_acero_psi * area_in2)
        tramos_info.append({
            "codigo": cod,
            "diametro_in": diam_in,
            "area_in2": area_in2,
            "longitud_ft": long_ft,
            "fraccion": frac,
            "peso_flotado_lb": peso_flot_lb,
        })
        peso_total_flotado_lb += peso_flot_lb

    # Carrera efectiva estimada en el pistón (descontando estiramiento elástico)
    carrera_efectiva_in = max(0.0, d.carrera_superficie_in - estiramiento_varillas_in)

    # Dinámica simplificada
    frecuencia_natural_spm = 245000.0 / max(d.profundidad_bomba_ft, 1.0)
    relacion_vel = d.spm / frecuencia_natural_spm
    factor_dinamico = 1.0 + 0.45 * (relacion_vel ** 2)

    pprl_lb = peso_total_flotado_lb * factor_dinamico + f_fluid_lb
    mprl_lb = max(0.0, peso_total_flotado_lb * (2.0 - factor_dinamico))

    # Torque y selección con % de utilización
    rango_carga_lb = max(pprl_lb - mprl_lb, 0.0)
    factor_torque = factor_por_tipo_unidad(d.tipo_unidad)
    torque_pico_in_lb = rango_carga_lb * (d.carrera_superficie_in / 2.0) * factor_torque
    torque_pico_lb_ft = torque_pico_in_lb / 12.0

    candidatas = [
        u for u in UNIDADES_CATALOGO
        if (d.tipo_unidad == "Cualquiera (Automática)" or d.tipo_unidad in u[0])
        and u[1] >= pprl_lb
        and u[2] >= torque_pico_in_lb
        and u[3] >= d.carrera_superficie_in
    ]
    if candidatas:
        u_sel = candidatas[0]
        unidad_sugerida = u_sel[0]
        uso_carga_pct = (pprl_lb / u_sel[1]) * 100.0
        uso_torque_pct = (torque_pico_in_lb / u_sel[2]) * 100.0
    else:
        unidad_sugerida = "Fuera de rango estándar (revisar diseño)"
        uso_carga_pct = 0.0
        uso_torque_pct = 0.0

    # Goodman modificado en el tope de cada tramo
    peso_acum_arriba_lb = 0.0
    evaluacion_varillas = []
    for t in tramos_info:
        area_in2 = t["area_in2"]
        c_max = max(0.0, pprl_lb - peso_acum_arriba_lb)
        c_min = max(0.0, mprl_lb - peso_acum_arriba_lb)
        s_max = c_max / area_in2
        s_min = c_min / area_in2
        s_adm = ((d.resistencia_traccion_psi / 4.0) + 0.5625 * s_min) * d.factor_servicio
        pct_goodman = ((c_max - c_min) / max((s_adm - s_min) * area_in2, 1.0)) * 100.0
        evaluacion_varillas.append({
            "codigo": t["codigo"],
            "diametro_in": t["diametro_in"],
            "longitud_ft": t["longitud_ft"],
            "s_max_psi": s_max,
            "s_min_psi": s_min,
            "s_adm_psi": s_adm,
            "porcentaje_goodman": pct_goodman,
            "ok": pct_goodman <= 100.0,
        })
        peso_acum_arriba_lb += t["peso_flotado_lb"]

    goodman_critico = max(evaluacion_varillas, key=lambda x: x["porcentaje_goodman"])

    # Caudal basado en carrera efectiva del pistón
    desplazamiento_teorico_bpd = 0.1166 * (d.diametro_bomba_in ** 2) * carrera_efectiva_in * d.spm
    caudal_estimado_bpd = desplazamiento_teorico_bpd * d.eficiencia_volumetrica
    caudal_estimado_m3d = caudal_estimado_bpd * 0.158987

    # Potencia en vástago pulido (PRHP) y motor sugerido (eficiencia mecánica ~75%)
    prhp = (f_fluid_lb * (d.carrera_superficie_in / 12.0) * d.spm) / 33000.0
    hp_motor_sugerido = math.ceil((prhp / 0.75) / 5.0) * 5 if prhp > 0 else 5

    pos_in, carga_lb = generar_carta_cuadrada(
        carrera_in=d.carrera_superficie_in,
        pprl_lb=pprl_lb,
        mprl_lb=mprl_lb,
        eficiencia_vol=d.eficiencia_volumetrica,
    )

    return {
        "pprl_lb": pprl_lb,
        "mprl_lb": mprl_lb,
        "sumergencia_ft": sumergencia_ft,
        "estiramiento_in": estiramiento_varillas_in,
        "carrera_efectiva_in": carrera_efectiva_in,
        "torque_pico_in_lb": torque_pico_in_lb,
        "torque_pico_lb_ft": torque_pico_lb_ft,
        "unidad_sugerida": unidad_sugerida,
        "uso_carga_pct": uso_carga_pct,
        "uso_torque_pct": uso_torque_pct,
        "prhp": prhp,
        "hp_motor_sugerido": hp_motor_sugerido,
        "evaluacion_varillas": evaluacion_varillas,
        "goodman_critico": goodman_critico,
        "carga_fluido_fo_lb": f_fluid_lb,
        "peso_total_flotado_lb": peso_total_flotado_lb,
        "caudal_teorico_bpd": desplazamiento_teorico_bpd,
        "caudal_estimado_bpd": caudal_estimado_bpd,
        "caudal_estimado_m3d": caudal_estimado_m3d,
        "pos_in": pos_in,
        "carga_lb": carga_lb,
        "tramos_info": tramos_info,
    }


def armar_figuras(d: DatosPozo, res: Dict):
    es_metrico = d.unidad_sistema.startswith("Métrico")
    fac_long = 0.3048 if es_metrico else 1.0
    fac_carrera = 25.4 if es_metrico else 1.0
    fac_carga = 0.00444822 if es_metrico else 1.0
    fac_psi = 0.00689476 if es_metrico else 1.0

    etq_prof = "Profundidad [m]" if es_metrico else "Profundidad [ft]"
    etq_pos = "Posición vástago [mm]" if es_metrico else "Posición vástago [in]"
    etq_carga = "Carga [kN]" if es_metrico else "Carga [lb]"
    etq_esf = "Esfuerzo [MPa]" if es_metrico else "Tensión [psi]"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.35, 0.85]})

    # 1. Carta Dinamométrica
    pos_plot = res["pos_in"] * fac_carrera
    carga_plot = res["carga_lb"] * fac_carga
    pprl_plot = res["pprl_lb"] * fac_carga
    mprl_plot = res["mprl_lb"] * fac_carga
    ax1.plot(pos_plot, carga_plot, color="#1f77b4", lw=2.2, label="Carta en superficie")
    ax1.axhline(pprl_plot, color="#d62728", ls="--", lw=1.1, label=f"PPRL ({pprl_plot:,.1f} {'kN' if es_metrico else 'lb'})")
    ax1.axhline(mprl_plot, color="#2ca02c", ls="--", lw=1.1, label=f"MPRL ({mprl_plot:,.1f} {'kN' if es_metrico else 'lb'})")
    ax1.set_title("Carta Dinamométrica")
    ax1.set_xlabel(etq_pos)
    ax1.set_ylabel(etq_carga)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(fontsize=7.8)

    # 2. Diagrama de Goodman Modificado
    max_smin = max(ev["s_min_psi"] for ev in res["evaluacion_varillas"])
    max_smax = max(ev["s_max_psi"] for ev in res["evaluacion_varillas"])
    max_x_psi = max(max_smin * 1.4, d.resistencia_traccion_psi * 0.35, 10000.0)
    x_vals = np.linspace(0.0, max_x_psi, 200)
    y_adm = ((d.resistencia_traccion_psi / 4.0) + 0.5625 * x_vals) * d.factor_servicio

    ax2.plot(x_vals * fac_psi, y_adm * fac_psi, color="#d62728", lw=2.1, label=f"Límite Goodman (SF={d.factor_servicio})")
    ax2.plot(x_vals * fac_psi, x_vals * fac_psi, color="#7f7f7f", ls="-.", lw=1.1, label="S_max = S_min")
    colores = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, ev in enumerate(res["evaluacion_varillas"]):
        ax2.scatter(
            [ev["s_min_psi"] * fac_psi],
            [ev["s_max_psi"] * fac_psi],
            color=colores[idx % len(colores)],
            marker="o" if ev["ok"] else "X",
            s=85,
            zorder=5,
            label=f"Varilla #{ev['codigo']} ({ev['porcentaje_goodman']:.1f}%)",
        )
    ax2.set_xlim(0, max_x_psi * fac_psi)
    ax2.set_ylim(0, max(y_adm.max(), max_smax * 1.2) * 1.05 * fac_psi)
    ax2.set_title("Goodman Modificado")
    ax2.set_xlabel(f"S_min — {etq_esf}")
    ax2.set_ylabel(f"S_max — {etq_esf}")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=7.8)

    # 3. Esquema simplificado del pozo (Wellbore Schematic)
    prof_bomba_p = d.profundidad_bomba_ft * fac_long
    nivel_din_p = d.nivel_dinamico_ft * fac_long
    ax3.fill_between([-1, 1], nivel_din_p, prof_bomba_p, color="#17becf", alpha=0.22, label="Nivel dinámico / fluido")
    ax3.plot([-1, -1], [0, prof_bomba_p * 1.06], color="#333333", lw=2.5)
    ax3.plot([1, 1], [0, prof_bomba_p * 1.06], color="#333333", lw=2.5)

    prof_top = 0.0
    colores_tramo = ["#1f77b4", "#ff7f0e"]
    for idx, t in enumerate(res["tramos_info"]):
        prof_bot = prof_top + t["longitud_ft"] * fac_long
        ancho = 3.6 if idx == 0 else 2.2
        ax3.plot([0, 0], [prof_top, prof_bot], color=colores_tramo[idx % 2], lw=ancho, label=f"Varilla #{t['codigo']}")
        prof_top = prof_bot

    ax3.scatter([0], [prof_bomba_p], color="#d62728", s=95, marker="s", zorder=5, label="Bomba subsuelo")
    ax3.axhline(nivel_din_p, color="#17becf", ls="--", lw=1.4)
    ax3.invert_yaxis()
    ax3.set_xlim(-1.4, 1.4)
    ax3.set_xticks([])
    ax3.set_title("Esquema de Pozo")
    ax3.set_ylabel(etq_prof)
    ax3.legend(loc="lower center", fontsize=7.2, framealpha=0.9)

    plt.tight_layout()
    return fig


st.title("🛢️ Diseño de Bombeo Mecánico (SRP) — Herramienta Abierta")
st.caption("Cálculo de unidad, torque, potencia, estiramiento, carrera efectiva, Goodman por escalón y esquema de pozo.")

with st.form("form_pozo"):
    st.subheader("1. Parámetros de entrada")
    c1, c2, c3 = st.columns(3)

    with c1:
        unidad_sistema = st.selectbox("Unidades de visualización", ["Campo (ft / in / bbl)", "Métrico (m / mm / m³)"])
        tipo_unidad = st.selectbox("Tipo de unidad de bombeo", ["Cualquiera (Automática)", "Convencional", "Mark II", "Air Balanced"])
        prof_bomba = st.number_input("Profundidad de bomba [ft]", min_value=200.0, max_value=20000.0, value=4500.0, step=100.0)
        nivel_din = st.number_input("Nivel dinámico de fluido [ft]", min_value=50.0, max_value=20000.0, value=3200.0, step=100.0)
        sg_liq = st.number_input("Gravedad específica líquido (SG)", min_value=0.50, max_value=1.50, value=0.92, step=0.01)

    with c2:
        config_varillas = st.text_input("Configuración de varillas (pareja API, ej. 76, 87, 65)", value="76")
        frac_sup = st.slider("Fracción tramo superior", min_value=0.20, max_value=0.90, value=0.55, step=0.05)
        uts_psi = st.number_input("Resistencia tracción UTS [psi]", min_value=50000.0, max_value=180000.0, value=115000.0, step=5000.0)
        sf = st.number_input("Factor de servicio (SF)", min_value=0.50, max_value=1.10, value=0.90, step=0.05)

    with c3:
        d_bomba = st.number_input("Diámetro de bomba [in]", min_value=1.00, max_value=5.00, value=1.75, step=0.25)
        carrera_in = st.number_input("Carrera en superficie [in]", min_value=12.0, max_value=240.0, value=100.0, step=4.0)
        spm = st.number_input("Golpes por minuto (SPM)", min_value=1.0, max_value=30.0, value=10.0, step=0.5)
        ef_vol = st.number_input("Eficiencia volumétrica (0 a 1)", min_value=0.10, max_value=1.00, value=0.78, step=0.02)

    st.form_submit_button("Calcular diseño completo")

datos = DatosPozo(
    unidad_sistema=unidad_sistema,
    tipo_unidad=tipo_unidad,
    config_varillas=config_varillas,
    fraccion_tramo_superior=frac_sup,
    profundidad_bomba_ft=prof_bomba,
    nivel_dinamico_ft=nivel_din,
    gravedad_especifica_liq=sg_liq,
    resistencia_traccion_psi=uts_psi,
    factor_servicio=sf,
    diametro_bomba_in=d_bomba,
    carrera_superficie_in=carrera_in,
    spm=spm,
    eficiencia_volumetrica=ef_vol,
)

res = calcular_bombeo_mecanico(datos)
es_metrico = datos.unidad_sistema.startswith("Métrico")

st.divider()
st.subheader("2. Resultados clave del sistema")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Unidad sugerida", res["unidad_sugerida"])
m2.metric("Torque pico", f"{res['torque_pico_lb_ft']:,.0f} lb-ft", f"Uso: {res['uso_torque_pct']:.0f}%" if res["uso_torque_pct"] else "Fuera de rango")
g_crit = res["goodman_critico"]
m3.metric(f"Goodman (#{g_crit['codigo']})", f"{g_crit['porcentaje_goodman']:.1f}%", "OK" if g_crit["ok"] else "EXCEDIDO")
m4.metric("Motor sugerido", f"{res['hp_motor_sugerido']} HP", f"PRHP: {res['prhp']:.1f} HP")
if es_metrico:
    m5.metric("Caudal efectivo", f"{res['caudal_estimado_m3d']:.1f} m³/d", f"{res['caudal_estimado_bpd']:.1f} bbl/d")
else:
    m5.metric("Caudal efectivo", f"{res['caudal_estimado_bpd']:.1f} bbl/d", f"{res['caudal_estimado_m3d']:.1f} m³/d")

# Ficha técnica expandible para la defensa con los profes
with st.expander("📋 Ver memoria técnica detallada (estiramiento, carrera efectiva y utilización)"):
    k1, k2 = st.columns(2)
    with k1:
        st.write(f"- **PPRL:** {res['pprl_lb']:,.0f} lb | **MPRL:** {res['mprl_lb']:,.0f} lb")
        st.write(f"- **Uso estructural de la unidad:** {res['uso_carga_pct']:.1f}%")
        st.write(f"- **Sumergencia de bomba:** {res['sumergencia_ft'] * (0.3048 if es_metrico else 1.0):,.1f} {'m' if es_metrico else 'ft'}")
    with k2:
        st.write(f"- **Estiramiento elástico de sarta:** {res['estiramiento_in']:.2f} in")
        st.write(f"- **Carrera efectiva del pistón (S_p):** {res['carrera_efectiva_in']:.2f} in")
        st.write(f"- **Carga de fluido (Fo):** {res['carga_fluido_fo_lb']:,.0f} lb | **Peso flotado varillas:** {res['peso_total_flotado_lb']:,.0f} lb")

    csv_resumen = (
        "Parametro,Valor\n"
        f"Unidad sugerida,{res['unidad_sugerida']}\n"
        f"Torque pico [lb-ft],{res['torque_pico_lb_ft']:.1f}\n"
        f"Uso torque [%],{res['uso_torque_pct']:.1f}\n"
        f"Uso carga estructural [%],{res['uso_carga_pct']:.1f}\n"
        f"PRHP [HP],{res['prhp']:.2f}\n"
        f"Motor sugerido [HP],{res['hp_motor_sugerido']}\n"
        f"Estiramiento varillas [in],{res['estiramiento_in']:.2f}\n"
        f"Carrera efectiva pistón [in],{res['carrera_efectiva_in']:.2f}\n"
        f"Caudal estimado [bbl/d],{res['caudal_estimado_bpd']:.2f}\n"
        f"Caudal estimado [m3/d],{res['caudal_estimado_m3d']:.2f}\n"
        f"Goodman critico [%],{g_crit['porcentaje_goodman']:.1f}\n"
    )
    st.download_button(
        label="⬇️ Descargar resumen técnico (CSV)",
        data=csv_resumen,
        file_name="resumen_bombeo_mecanico.csv",
        mime="text/csv",
    )

st.divider()
st.subheader("3. Gráficos de diagnóstico y esquema del pozo")
st.pyplot(armar_figuras(datos, res))
