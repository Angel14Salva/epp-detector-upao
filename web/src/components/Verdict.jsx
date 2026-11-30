import { STATUS } from "../api";

export function VerdictBanner({ result }) {
  if (!result) return null;
  const s = STATUS[result.verdict];
  const sum = result.summary;
  return (
    <div className="verdict" style={{ "--c": s.color }}>
      <span className="eyebrow">Veredicto</span>
      <strong>{result.verdict_text}</strong>
      <div className="verdict-stats">
        <span><b>{sum.personas}</b> {sum.personas === 1 ? "persona" : "personas"}</span>
        <span><b>{sum.cumplen}</b> cumplen</span>
        <span><b>{sum.incumplen}</b> incumplen</span>
        <span><b>{sum.revisar}</b> revisar</span>
      </div>
    </div>
  );
}

export function PersonList({ persons = [] }) {
  if (!persons.length) return <p className="muted">No se detectaron personas en la imagen.</p>;
  return (
    <ul className="persons">
      {persons.map((p) => {
        const s = STATUS[p.status];
        return (
          <li key={p.id} style={{ "--c": s.color }}>
            <div className="person-head">
              <span>Persona {p.id + 1}</span>
              <span className="tag">{s.label}</span>
            </div>
            {p.missing_es.length > 0 && <p><span className="k miss">Falta</span>{p.missing_es.join(", ")}</p>}
            {p.worn_es.length > 0 && <p><span className="k worn">Lleva</span>{p.worn_es.join(", ")}</p>}
            {p.not_seen_es.length > 0 && <p><span className="k seen">No visible</span>{p.not_seen_es.join(", ")}</p>}
          </li>
        );
      })}
    </ul>
  );
}

export function Legend() {
  return (
    <div className="legend">
      <span><i style={{ background: "var(--blue)" }} />EPP puesto</span>
      <span><i style={{ background: "var(--orange)" }} />EPP ausente</span>
      <span><i className="dash" />Persona</span>
    </div>
  );
}
