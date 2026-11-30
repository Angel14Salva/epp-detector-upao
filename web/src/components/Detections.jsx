import { GROUP_COLOR } from "../api";

// Dibuja las cajas en coordenadas de la imagen original con un SVG del mismo tamaño.
export default function Detections({ src, media = "img", w, h, boxes = [], selected, onSelect, mediaRef, children }) {
  const ar = w && h ? w / h : 16 / 9;
  // ancho limitado para que la altura nunca pase de 72vh y la caja no se deforme
  return (
    <div className="stage" style={{ aspectRatio: `${ar}`, width: `min(100%, calc(72vh * ${ar}))` }}>
      {media === "img" && src && <img src={src} alt="Imagen analizada" />}
      {media === "video" && <video ref={mediaRef} src={src} controls playsInline />}
      {media === "webcam" && <video ref={mediaRef} autoPlay muted playsInline />}
      {children}
      {w && h && (
        <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="boxes">
          {boxes.map((b, i) => {
            const [x1, y1, x2, y2] = b.xyxy;
            const color = GROUP_COLOR[b.group];
            const isPerson = b.group === "person";
            const isSel = selected && selected.xyxy === b.xyxy;
            const fs = Math.max(12, Math.round(w / 60));
            return (
              <g
                key={i}
                className={onSelect && !isPerson ? "box clickable" : "box"}
                onClick={onSelect && !isPerson ? () => onSelect(b) : undefined}
              >
                <rect
                  x={x1} y={y1} width={x2 - x1} height={y2 - y1}
                  fill={isSel ? "rgba(244,196,48,0.18)" : "transparent"}
                  stroke={isSel ? "var(--yellow)" : color}
                  strokeWidth={Math.max(2, w / 400) * (isSel ? 1.8 : 1)}
                  strokeDasharray={isPerson ? `${w / 120} ${w / 160}` : undefined}
                  vectorEffect="non-scaling-stroke"
                />
                {!isPerson && (
                  <>
                    <rect x={x1} y={Math.max(0, y1 - fs * 1.45)} width={(b.cls_es.length + 5) * fs * 0.62} height={fs * 1.45} fill={isSel ? "var(--yellow)" : color} />
                    <text x={x1 + fs * 0.35} y={Math.max(0, y1 - fs * 1.45) + fs * 1.08} fontSize={fs} className="box-label">
                      {b.cls_es} {Math.round(b.conf * 100)}%
                    </text>
                  </>
                )}
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
