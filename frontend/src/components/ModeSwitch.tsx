import type { Mode } from "../api";

interface Props {
  value: Mode;
  onChange: (m: Mode) => void;
  disabled?: boolean;
  llmEnabled?: boolean;
}

const labels: Record<Mode, string> = {
  llm_text: "LLM Text",
  text:     "Cadrille Text",
  img:      "Image",
  pc:       "Point Cloud",
};

const tips: Record<Mode, string> = {
  llm_text: "Use an external LLM (OpenAI / DeepSeek / etc.) to write code from text.",
  text:     "Cadrille's own text head (weak — prefer LLM Text).",
  img:      "Mesh → 4-view render, or single photo, fed to cadrille.",
  pc:       "Mesh → 256 FPS points, fed to cadrille. Strongest cadrille modality.",
};

export function ModeSwitch({ value, onChange, disabled, llmEnabled }: Props) {
  const modes: Mode[] = ["llm_text", "text", "img", "pc"];
  return (
    <div className="mode-switch" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
      {modes.map((m) => {
        const isLlmDisabled = m === "llm_text" && !llmEnabled;
        return (
          <button
            key={m}
            className={m === value ? "active" : ""}
            onClick={() => !disabled && !isLlmDisabled && onChange(m)}
            disabled={disabled || isLlmDisabled}
            title={isLlmDisabled
              ? "LLM_API_KEY is not configured on the backend"
              : tips[m]}
            style={isLlmDisabled ? { opacity: 0.4 } : undefined}
          >
            {labels[m]}
          </button>
        );
      })}
    </div>
  );
}
