import { useState } from "react";
import { api } from "../api";

const METHODS = {
  occlusion: {
    name: "Oclusión",
    help: "Tapa la imagen por partes y mide cuánto baja la confianza de ESTA caja. Es la más confiable, pero la más lenta: en el servidor gratuito puede tardar 1-2 minutos.",
    perBox: true,
  },
  gradcam: {
    name: "Grad-CAM",
    help: "Usa los gradientes de la red para ver qué zonas activaron ESTA caja. Rápido.",
    perBox: true,
  },
  eigencam: {
    name: "EigenCAM",
    help: "Mapa GENERAL de en qué se fija la red en toda la imagen (no es específico de esta caja). Rápido.",
    perBox: false,
  },
};

export default function ExplainPanel({ file, box, onClose, methods = ["occlusion"] }) {
  const available = Object.keys(METHODS).filter((m) => methods.includes(m));
  const [method, setMethod] = useState(available[0] || "occlusion");
  const [state, setState] = useState({ loading: false, data: null, error: null });

  const run = async (m = method) => {
    setMethod(m);
    setState({ loading: true, data: null, error: null });
    try {
      setState({ loading: false, data: await api.explain(file, box, m), error: null });
    } catch (e) {
      setState({ loading: false, data: null, error: e.message });
    }
  };

  const d = state.data;
  const on = d && (d.pointing_hit || d.concentration >= 2);

  return (
    <section className="panel explain">
      <header>
        <div>
          <span className="eyebrow">¿Por qué?</span>
          <h3>{box.cls_es} · {Math.round(box.conf * 100)}%</h3>
        </div>
        <button className="ghost" onClick={onClose} aria-label="Cerrar explicación">Cerrar</button>
      </header>
      <div className="seg">
        {available.map((k) => [k, METHODS[k]]).map(([k, v]) => (
          <button key={k} className={method === k ? "on" : ""} onClick={() => run(k)} disabled={state.loading}>
            {v.name}
          </button>
        ))}
      </div>
      <p className="muted small">{METHODS[method].help}</p>
      {!d && !state.loading && !state.error && (
        <button className="primary" onClick={() => run()}>Generar mapa de calor</button>
      )}
      {state.loading && <div className="loading">Calculando {METHODS[method].name}…</div>}
      {state.error && <p className="error">{state.error}</p>}
      {d && (
        <>
          <img className="heatmap" src={`data:image/jpeg;base64,${d.overlay_b64}`} alt={`Mapa de calor ${METHODS[d.method].name} para ${box.cls_es}`} />
          <div className="xai-stats">
            <span><b>{d.pointing_hit ? "Sí" : "No"}</b> punto más caliente dentro de la caja</span>
            <span><b>{d.concentration.toFixed(1)}×</b> atención en la caja vs. el promedio</span>
          </div>
          <p className="small">
            {!METHODS[d.method].perBox
              ? "EigenCAM muestra la atención general de la red; el recuadro blanco es solo referencia."
              : on
                ? "El modelo se apoya en el propio objeto (recuadro blanco) para esta detección."
                : "El modelo usa sobre todo el contexto (cuerpo, fondo), no el objeto: es una detección menos confiable."}
          </p>
        </>
      )}
    </section>
  );
}
