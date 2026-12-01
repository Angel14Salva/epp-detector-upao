import { useEffect, useState } from "react";
import { api } from "../api";
import Detections from "./Detections";
import ExplainPanel from "./ExplainPanel";
import { Legend, PersonList, VerdictBanner } from "./Verdict";
import Dropzone from "./Dropzone";

export default function ImageTab({ methods }) {
  const [file, setFile] = useState(null);
  const [src, setSrc] = useState(null);
  const [conf, setConf] = useState(0.5);
  const [auto, setAuto] = useState(true); // umbral óptimo por clase (calibrado en validación)
  const [closeUp, setCloseUp] = useState(false); // modo multiescala para fotos de cerca
  const [result, setResult] = useState(null);
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const analyse = async (f = file, c = conf, a = auto, cu = closeUp) => {
    if (!f) return;
    setLoading(true); setError(null); setSelected(null);
    try { setResult(await api.detectImage(f, a ? undefined : c, cu)); }
    catch (e) { setError(e.message); setResult(null); }
    finally { setLoading(false); }
  };

  const onFile = (f) => {
    setFile(f); setResult(null);
    setSrc((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(f); });
    analyse(f);
  };

  useEffect(() => () => src && URL.revokeObjectURL(src), [src]);

  const visible = result?.boxes || [];
  const missing = visible.filter((b) => b.group === "missing");

  return (
    <div className="layout">
      <div className="main-col">
        {!src ? (
          <Dropzone accept="image/*" onFile={onFile} title="Sube una foto de obra" hint="JPG o PNG · arrastra o haz clic" />
        ) : (
          <>
            <Detections src={src} w={result?.image_size.w} h={result?.image_size.h} boxes={visible} selected={selected} onSelect={setSelected} />
            <div className="toolbar">
              <Legend />
              <div className="conf">
                <label className="check" title="Para primeros planos: analiza también la foto alejada. Es unas 3 veces más lento.">
                  <input type="checkbox" checked={closeUp} onChange={(e) => { setCloseUp(e.target.checked); analyse(file, conf, auto, e.target.checked); }} />
                  Foto de cerca
                </label>
                <label className="check">
                  <input type="checkbox" checked={auto} onChange={(e) => { setAuto(e.target.checked); analyse(file, conf, e.target.checked); }} />
                  Umbral automático por clase
                </label>
                {!auto && (
                  <label>
                    Umbral <b>{conf.toFixed(2)}</b>
                    <input type="range" min="0.1" max="0.9" step="0.05" value={conf}
                      onChange={(e) => setConf(+e.target.value)} onMouseUp={() => analyse()} onTouchEnd={() => analyse()} onKeyUp={() => analyse()} />
                  </label>
                )}
              </div>
              <Dropzone compact accept="image/*" onFile={onFile} title="Otra imagen" />
            </div>
            {result && <p className="muted small">Toca una caja para ver por qué el modelo la detectó. Inferencia: {result.inference_ms} ms{result.multiscale ? " (modo foto de cerca: 3 escalas)" : ""}. Si es un primer plano y faltan objetos, activa «Foto de cerca».</p>}
          </>
        )}
        {loading && <div className="loading">Analizando…</div>}
        {error && <p className="error">{error}</p>}
      </div>

      <aside className="side-col">
        {result && <VerdictBanner result={result} />}
        {selected && <ExplainPanel key={selected.xyxy.join()} file={file} box={selected} methods={methods} onClose={() => setSelected(null)} />}
        {result && !selected && missing.length > 0 && (
          <button className="primary block" onClick={() => setSelected(missing.reduce((a, b) => (a.conf > b.conf ? a : b)))}>
            Explicar la ausencia más clara
          </button>
        )}
        {result && (
          <section className="panel">
            <span className="eyebrow">Por persona</span>
            <PersonList persons={result.persons} />
          </section>
        )}
        {!result && !loading && (
          <section className="panel intro">
            <span className="eyebrow">Cómo funciona</span>
            <ol>
              <li>YOLO11n detecta personas, EPP puesto y EPP ausente.</li>
              <li>Cada EPP se asigna a la persona que lo contiene.</li>
              <li>Cada persona queda como <b>cumple</b>, <b>incumple</b> o <b>revisar</b> (EPP no visible).</li>
              <li>Con <b>¿Por qué?</b> ves qué zonas usó el modelo (oclusión, Grad-CAM o EigenCAM).</li>
            </ol>
          </section>
        )}
      </aside>
    </div>
  );
}
