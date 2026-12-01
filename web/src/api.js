// Cliente de la API. Mismo origen: en desarrollo lo reenvía Vite, en producción lo sirve FastAPI.

async function post(path, file, params = {}) {
  const form = new FormData();
  form.append("file", file);
  const qs = new URLSearchParams(
    Object.entries(params).filter(([, v]) => v !== undefined && v !== null)
  ).toString();
  const res = await fetch(`${path}${qs ? `?${qs}` : ""}`, { method: "POST", body: form });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Error ${res.status}`);
  return data;
}

export const api = {
  health: () => fetch("/health").then((r) => r.json()),
  detectImage: (file, conf, multiscale) => post("/detect/image", file, { conf, multiscale: multiscale || undefined }),
  detectVideo: (file, conf) => post("/detect/video", file, { conf }),
  explain: (file, box, method) =>
    post("/explain", file, {
      method,
      cls: box?.cls,
      x1: box?.xyxy[0],
      y1: box?.xyxy[1],
      x2: box?.xyxy[2],
      y2: box?.xyxy[3],
    }),
  webcamSocket: () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    return ws;
  },
};

export const STATUS = {
  cumple: { label: "Cumple", color: "var(--blue)" },
  incumple: { label: "Incumple", color: "var(--orange)" },
  revisar: { label: "Revisar", color: "var(--yellow)" },
  sin_personas: { label: "Sin personas", color: "var(--muted)" },
};

export const GROUP_COLOR = {
  worn: "var(--blue)",
  missing: "var(--orange)",
  person: "var(--muted)",
  other: "var(--muted)",
};
