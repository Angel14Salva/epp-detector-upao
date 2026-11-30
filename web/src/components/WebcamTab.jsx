import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import Detections from "./Detections";
import { Legend, PersonList, VerdictBanner } from "./Verdict";

export default function WebcamTab() {
  const video = useRef(null);
  const canvas = useRef(document.createElement("canvas"));
  const ws = useRef(null);
  const busy = useRef(false);
  const [on, setOn] = useState(false);
  const [result, setResult] = useState(null);
  const [fps, setFps] = useState(0);
  const [error, setError] = useState(null);

  const stop = () => {
    ws.current?.close();
    ws.current = null;
    const stream = video.current?.srcObject;
    stream?.getTracks().forEach((t) => t.stop());
    if (video.current) video.current.srcObject = null;
    setOn(false);
  };

  const start = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      video.current.srcObject = stream;
      const sock = api.webcamSocket();
      let last = performance.now();
      sock.onmessage = (ev) => {
        busy.current = false;
        const data = JSON.parse(ev.data);
        if (data.error) return;
        setResult(data);
        const now = performance.now();
        setFps(Math.round(1000 / (now - last)));
        last = now;
      };
      sock.onerror = () => setError("No se pudo conectar con la API por WebSocket.");
      ws.current = sock;
      setOn(true);
    } catch (e) {
      setError("No se pudo acceder a la cámara. Revisa los permisos del navegador.");
    }
  };

  // Envía un fotograma solo cuando llegó la respuesta del anterior (sin acumular cola).
  useEffect(() => {
    if (!on) return;
    const id = setInterval(() => {
      const v = video.current, sock = ws.current;
      if (!v || !sock || sock.readyState !== 1 || busy.current || !v.videoWidth) return;
      const c = canvas.current;
      c.width = v.videoWidth; c.height = v.videoHeight;
      c.getContext("2d").drawImage(v, 0, 0);
      busy.current = true;
      c.toBlob((b) => b && sock.send(b), "image/jpeg", 0.75);
    }, 100);
    return () => clearInterval(id);
  }, [on]);

  useEffect(() => stop, []);

  return (
    <div className="layout">
      <div className="main-col">
        <Detections media="webcam" mediaRef={video} w={result?.image_size.w || 640} h={result?.image_size.h || 480} boxes={on ? result?.boxes || [] : []}>
          {!on && (
            <div className="stage-cover">
              <button className="primary" onClick={start}>Encender cámara</button>
              <span className="muted small">El video se procesa en el servidor y no se guarda.</span>
            </div>
          )}
        </Detections>
        <div className="toolbar">
          <Legend />
          {on && <span className="mono small">{fps} fps · {result?.inference_ms ?? "—"} ms</span>}
          {on && <button className="ghost" onClick={stop}>Detener</button>}
        </div>
        {error && <p className="error">{error}</p>}
      </div>
      <aside className="side-col">
        {on && result && <VerdictBanner result={result} />}
        {on && result && (
          <section className="panel">
            <span className="eyebrow">Por persona</span>
            <PersonList persons={result.persons} />
          </section>
        )}
      </aside>
    </div>
  );
}
