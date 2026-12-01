import { useEffect, useState } from "react";
import { api } from "./api";
import ImageTab from "./components/ImageTab";
import VideoTab from "./components/VideoTab";
import WebcamTab from "./components/WebcamTab";

const TABS = [
  { id: "image", label: "Imagen", el: (h) => <ImageTab methods={h?.explain_methods} /> },
  { id: "video", label: "Video", el: () => <VideoTab /> },
  { id: "webcam", label: "Webcam", el: () => <WebcamTab /> },
];

export default function App() {
  const [tab, setTab] = useState("image");
  const [health, setHealth] = useState(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth({ status: "down" }));
  }, []);

  const ok = health?.status === "ok";

  return (
    <>
      <div className="tape" aria-hidden="true" />
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden="true" />
          <div>
            <h1>EPP Detector</h1>
            <span className="mono small muted">YOLO11s · Construction-PPE v1+v2 · Grupo 1 UPAO</span>
          </div>
        </div>
        <nav className="tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? "on" : ""} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
        <span className={`status mono small ${ok ? "ok" : "down"}`}>
          {health == null ? "conectando…" : ok ? `${health.model} · ${health.backend} · ${health.classes.length} clases` : "API sin conexión"}
        </span>
      </header>
      <main>{TABS.find((t) => t.id === tab).el(health)}</main>
      <footer className="mono small muted">
        Machine Learning · UPAO 2026-20 · Prof. Heber Abanto · Las detecciones son una ayuda al supervisor, no reemplazan la inspección.
      </footer>
    </>
  );
}
