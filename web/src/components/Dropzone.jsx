import { useRef, useState } from "react";

export default function Dropzone({ accept, onFile, title, hint, compact }) {
  const input = useRef(null);
  const [over, setOver] = useState(false);
  const pick = (files) => files && files[0] && onFile(files[0]);

  if (compact) {
    return (
      <>
        <button className="ghost" onClick={() => input.current.click()}>{title}</button>
        <input ref={input} type="file" accept={accept} hidden onChange={(e) => pick(e.target.files)} />
      </>
    );
  }
  return (
    <div
      className={`dropzone ${over ? "over" : ""}`}
      role="button"
      tabIndex={0}
      onClick={() => input.current.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
    >
      <div className="dz-mark" aria-hidden="true" />
      <strong>{title}</strong>
      <span className="muted">{hint}</span>
      <input ref={input} type="file" accept={accept} hidden onChange={(e) => pick(e.target.files)} />
    </div>
  );
}
