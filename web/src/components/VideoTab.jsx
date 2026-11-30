import { useEffect, useRef, useState } from "react";
import { api, STATUS } from "../api";
import Detections from "./Detections";
import Dropzone from "./Dropzone";
import { Legend } from "./Verdict";

export default function VideoTab() {
  const [src, setSrc] = useState(null);
  const [result, setResult] = useState(null);
  const [frame, setFrame] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const video = useRef(null);

  const onFile = async (f) => {
    setSrc((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(f); });
    setResult(null); setFrame(null); setError(null); setLoading(true);
    try { setResult(await api.detectVideo(f)); }
    catch (e) { setError(e.message); }
    finally { setLoading(false); }
  };

  // Sincroniza las cajas con la reproducción: muestra la muestra analizada más cercana.
  useEffect(() => {
    const v = video.current;
    if (!v || !result) return;
    let raf;
    const tick = () => {
      const t = v.currentTime;
      let best = result.samples[0];
      for (const s of result.samples) if (Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
      setFrame(best);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [result, src]);

  const size = frame?.image_size || result?.samples[0]?.image_size;
  const rate = result?.compliance_rate;

  return (
    <div className="layout">
      <div className="main-col">
        {!src ? (
          <Dropzone accept="video/*" onFile={onFile} title="Sube un video de obra" hint="MP4 · se analiza 1 de cada 5 fotogramas" />
        ) : (
          <>
            <Detections media="video" mediaRef={video} src={src} w={size?.w} h={size?.h} boxes={frame?.boxes || []} />
            <div className="toolbar">
              <Legend />
              <Dropzone compact accept="video/*" onFile={onFile} title="Otro video" />
            </div>
          </>
        )}
        {loading && <div className="loading">Analizando video… puede tardar según su duración.</div>}
        {error && <p className="error">{error}</p>}
      </div>

      <aside className="side-col">
        {frame && (
          <div className="verdict" style={{ "--c": STATUS[frame.verdict].color }}>
            <span className="eyebrow">Fotograma {frame.frame} · {frame.t}s</span>
            <strong>{STATUS[frame.verdict].label}</strong>
            {frame.missing.length > 0 && <div className="verdict-stats"><span>Falta: {frame.missing.map((m) => result.missing_frequency[m]?.es || m).join(", ")}</span></div>}
          </div>
        )}
        {result && (
          <section className="panel">
            <span className="eyebrow">Resumen del video</span>
            <div className="big-stat">
              <b>{rate == null ? "—" : `${Math.round(rate * 100)}%`}</b>
              <span>de los fotogramas con personas cumplen</span>
            </div>
            <p className="muted small">{result.analysed_frames} fotogramas analizados de {result.total_frames}.</p>
            {Object.keys(result.missing_frequency).length > 0 && (
              <>
                <span className="eyebrow">EPP ausente más frecuente</span>
                <ul className="freq">
                  {Object.entries(result.missing_frequency).map(([k, v]) => (
                    <li key={k}>
                      <span>{v.es}</span>
                      <span className="bar"><i style={{ width: `${(v.frames / result.analysed_frames) * 100}%` }} /></span>
                      <b>{v.frames}</b>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </section>
        )}
      </aside>
    </div>
  );
}
