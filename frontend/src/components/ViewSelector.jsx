export default function ViewSelector({ modes, activeRole, onChange }) {
  return (
    <div className="view-selector" role="group" aria-label="Workspace view mode">
      {modes.map((mode) => (
        <button
          key={mode.id}
          type="button"
          className={activeRole === mode.id ? "selected" : ""}
          onClick={() => onChange(mode.id)}
          title={mode.description}
        >
          {mode.label}
        </button>
      ))}
    </div>
  );
}
