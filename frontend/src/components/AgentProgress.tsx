import type { GeometryReport } from "../api";

export interface AttemptInfo {
  round: number;
  ok: boolean;
  source?: string;        // 'cadrille' | 'llm' | 'llm_repair'
  stage?: string | null;
  error?: string | null;
  summary?: string | null;
  report?: GeometryReport | null;
}

interface Props {
  attempts: AttemptInfo[];
  currentRepairRound?: number | null;
  candidateProgress?: { i: number; total: number; temperature: number } | null;
}

const SOURCE_LABELS: Record<string, string> = {
  cadrille:   "cadrille",
  llm:        "LLM",
  llm_repair: "LLM repair",
};

export function AgentProgress({ attempts, currentRepairRound, candidateProgress }: Props) {
  if (attempts.length === 0 && !currentRepairRound && !candidateProgress) return null;
  return (
    <div className="agent-progress">
      <div className="agent-header">Agent attempts</div>
      {attempts.map((a) => (
        <AttemptRow key={a.round} attempt={a} />
      ))}
      {candidateProgress && (
        <div className="agent-row pending">
          <span className="agent-round">#{candidateProgress.i}</span>
          <span className="agent-stage">
            Sampling candidate {candidateProgress.i + 1}/{candidateProgress.total}
            (T={candidateProgress.temperature.toFixed(2)})…
          </span>
        </div>
      )}
      {currentRepairRound != null && (
        <div className="agent-row pending">
          <span className="agent-round">#{currentRepairRound}</span>
          <span className="agent-stage">LLM repairing…</span>
        </div>
      )}
    </div>
  );
}

function AttemptRow({ attempt }: { attempt: AttemptInfo }) {
  const ok = attempt.ok;
  const m = attempt.report?.metrics;
  const srcLabel = attempt.source ? SOURCE_LABELS[attempt.source] || attempt.source : "";
  return (
    <div className={`agent-row ${ok ? "ok" : "fail"}`}>
      <span className="agent-round">#{attempt.round}</span>
      <span className="agent-stage">
        {ok ? "✓ valid" : `✗ ${attempt.stage || "failed"}`}
        {srcLabel && <span className="agent-source"> ({srcLabel})</span>}
      </span>
      {ok && m && (
        <span className="agent-metrics">
          {m.volume != null && <>V={m.volume.toFixed(1)} </>}
          {m.bbox && (
            <>bbox=[{m.bbox.map((x) => x.toFixed(1)).join(", ")}] </>
          )}
          {m.chamfer_distance != null && (
            <>CD={m.chamfer_distance.toFixed(4)}</>
          )}
        </span>
      )}
      {!ok && attempt.summary && (
        <div className="agent-detail">{attempt.summary}</div>
      )}
    </div>
  );
}
