import { useEffect, useMemo, useRef, useState } from "react";
import Editor from "@monaco-editor/react";

import {
  executeCadquery,
  fileUrl,
  getHealth,
  inferStream,
  type GeometryReport,
  type HealthInfo,
  type Mode,
} from "./api";
import { AgentProgress, type AttemptInfo } from "./components/AgentProgress";
import { FileInput } from "./components/FileInput";
import { ModeSwitch } from "./components/ModeSwitch";
import { STLViewer } from "./components/STLViewer";

type RunState = "idle" | "streaming" | "executing" | "ok" | "error";

const defaultPrompts: Record<Mode, string> = {
  llm_text: "A cylindrical washer: outer radius 20 mm, inner radius 8 mm, thickness 3 mm.",
  text:     "A cylindrical washer.",
  pc:       "",
  img:      "",
};

export default function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [mode, setMode] = useState<Mode>("pc");
  const [prompt, setPrompt] = useState(defaultPrompts.pc);
  const [file, setFile] = useState<File | null>(null);
  const [maxTokens, setMaxTokens] = useState(800);
  const [temperature, setTemperature] = useState(0.1);

  const [useAgent, setUseAgent] = useState(true);
  const [useLlmFallback, setUseLlmFallback] = useState(true);
  const [maxRounds, setMaxRounds] = useState(2);
  const [nCandidates, setNCandidates] = useState(3);

  const [code, setCode] = useState("");
  const [stlUrl, setStlUrl] = useState("");
  const [stepUrl, setStepUrl] = useState("");
  const [state, setState] = useState<RunState>("idle");
  const [errorMsg, setErrorMsg] = useState("");

  const [attempts, setAttempts] = useState<AttemptInfo[]>([]);
  const [repairRound, setRepairRound] = useState<number | null>(null);
  const [candidateProgress, setCandidateProgress] = useState<
    { i: number; total: number; temperature: number } | null
  >(null);
  const [finalReport, setFinalReport] = useState<GeometryReport | null>(null);

  const cancelRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    getHealth().then((h) => {
      setHealth(h);
      if (h && !h.llm_text_enabled && mode === "llm_text") setMode("pc");
      if (h && !h.llm_fallback_enabled) setUseLlmFallback(false);
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const running = state === "streaming" || state === "executing";

  const fileExt = useMemo(() => {
    if (!file) return "";
    const i = file.name.lastIndexOf(".");
    return i === -1 ? "" : file.name.slice(i + 1).toLowerCase();
  }, [file]);

  const isPhoto = useMemo(
    () => ["png", "jpg", "jpeg", "webp"].includes(fileExt),
    [fileExt],
  );

  const canRun = useMemo(() => {
    if (running) return false;
    if (mode === "text" || mode === "llm_text") return prompt.trim().length > 0;
    if (mode === "pc") return !!file && ["stl","obj","step","stp","ply"].includes(fileExt);
    if (mode === "img") return !!file;
    return false;
  }, [mode, prompt, file, fileExt, running]);

  const requiresLlm = mode === "llm_text";
  const llmAvailable = health?.llm_text_enabled ?? false;
  const canRunMode = !requiresLlm || llmAvailable;

  useEffect(() => {
    if (!prompt.trim()) setPrompt(defaultPrompts[mode] || "");
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  const onRun = async () => {
    if (!canRun || !canRunMode) return;
    setCode("");
    setStlUrl("");
    setStepUrl("");
    setErrorMsg("");
    setAttempts([]);
    setRepairRound(null);
    setCandidateProgress(null);
    setFinalReport(null);
    setState("streaming");

    const payload: any = {
      max_new_tokens: maxTokens,
      temperature,
      use_agent: useAgent,
    };
    if (useAgent) {
      payload.max_rounds = maxRounds;
      payload.use_llm_fallback = useLlmFallback && llmAvailable;
      if (mode === "text" || mode === "pc" || mode === "img") {
        payload.n_candidates = nCandidates;
      }
    }

    let blob: Blob | null = null;
    if (mode === "text" || mode === "llm_text") {
      payload.prompt = prompt.trim();
    } else if (mode === "pc") {
      payload.ext = fileExt;
      blob = file;
    } else {
      payload.source = isPhoto ? "image" : "mesh";
      if (!isPhoto) payload.ext = fileExt;
      blob = file;
    }

    let finalCode = "";

    cancelRef.current = inferStream(mode, payload, blob, {
      onToken: (t) => {
        finalCode += t;
        setCode((c) => c + t);
      },
      onAgentEvent: (ev) => {
        if (ev.type === "candidate_start") {
          setCandidateProgress({ i: ev.i, total: nCandidates, temperature: ev.temperature });
          setCode("");
        } else if (ev.type === "candidate_done") {
          setCode(ev.code);
          setCandidateProgress(null);
        } else if (ev.type === "agent_attempt") {
          setAttempts((a) => [...a, {
            round: ev.round,
            ok: ev.ok,
            source: ev.source ?? undefined,
            stage: ev.stage ?? undefined,
            error: ev.error ?? undefined,
            summary: ev.summary ?? undefined,
            report: ev.report ?? undefined,
          }]);
          setRepairRound(null);
        } else if (ev.type === "agent_repair_start") {
          setRepairRound(ev.round);
          setCode("");
          finalCode = "";
        } else if (ev.type === "agent_repair_error") {
          setErrorMsg(`Repair ${ev.round} failed: ${ev.error}`);
        }
      },
      onDone: async (ev) => {
        const c = ev.code || finalCode;
        setCode(c);
        setFinalReport(ev.report ?? null);

        if (useAgent && ev.ok && ev.job_id) {
          setStlUrl(fileUrl(ev.job_id, "stl"));
          setStepUrl(fileUrl(ev.job_id, "step"));
          setState("ok");
          return;
        }
        if (useAgent && !ev.ok) {
          setErrorMsg("All agent attempts failed validation.");
          setState("error");
          return;
        }

        setState("executing");
        const result = await executeCadquery(c, 30);
        if (result.ok && result.job_id) {
          setStlUrl(fileUrl(result.job_id, "stl"));
          setStepUrl(fileUrl(result.job_id, "step"));
          setFinalReport(result.report ?? null);
          setState("ok");
        } else {
          setErrorMsg(
            (result.error || "Execution failed") +
            (result.traceback ? "\n\n" + result.traceback : "")
          );
          setFinalReport(result.report ?? null);
          setState("error");
        }
      },
      onError: (msg) => {
        setErrorMsg(msg);
        setState("error");
      },
    });
  };

  const onCancel = () => {
    cancelRef.current?.();
    setState("idle");
  };

  const onRerunExec = async () => {
    if (!code.trim() || running) return;
    setState("executing");
    setErrorMsg("");
    const result = await executeCadquery(code, 30);
    if (result.ok && result.job_id) {
      setStlUrl(fileUrl(result.job_id, "stl"));
      setStepUrl(fileUrl(result.job_id, "step"));
      setFinalReport(result.report ?? null);
      setState("ok");
    } else {
      setErrorMsg(
        (result.error || "Execution failed") +
        (result.traceback ? "\n\n" + result.traceback : "")
      );
      setFinalReport(result.report ?? null);
      setState("error");
    }
  };

  // Show Re-run button whenever there is code (after any successful generation,
  // or after a failure that the user might want to fix manually).
  const showRerunButton = !running && code.trim().length > 0 && state !== "idle";

  return (
    <div className="app">
      <header>
        <h1>Cadrille</h1>
        <span className="tag">Multi-modal CAD + Agent</span>
        <div style={{ flex: 1 }} />
        <StatusBadge state={state} />
      </header>

      <div className="layout">
        <div className="panel">
          <div className="section">
            <h3>Input Mode</h3>
            <ModeSwitch
              value={mode}
              onChange={setMode}
              disabled={running}
              llmEnabled={health?.llm_text_enabled ?? true}
            />
          </div>

          {(mode === "text" || mode === "llm_text") && (
            <div className="section">
              <h3>Description</h3>
              <textarea
                value={prompt}
                disabled={running}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Describe the CAD model."
              />
            </div>
          )}

          {mode === "pc" && (
            <div className="section">
              <h3>Mesh File</h3>
              <FileInput
                file={file}
                onChange={setFile}
                accept=".stl,.obj,.step,.stp,.ply"
                hint="STL / OBJ / STEP / PLY"
                disabled={running}
              />
            </div>
          )}

          {mode === "img" && (
            <div className="section">
              <h3>Input File</h3>
              <FileInput
                file={file}
                onChange={setFile}
                accept=".stl,.obj,.step,.stp,.ply,.png,.jpg,.jpeg"
                hint="Mesh -> 4-view render, or photo"
                disabled={running}
              />
              {file && (
                <small style={{ color: "var(--text-dim)", marginTop: 8, display: "block" }}>
                  Detected: {isPhoto ? "photo" : "mesh"}
                </small>
              )}
            </div>
          )}

          <div className="section">
            <h3>Agent mode</h3>
            <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <input
                type="checkbox"
                checked={useAgent}
                disabled={running}
                onChange={(e) => setUseAgent(e.target.checked)}
              />
              <span>Validate &amp; multi-sample (cadrille self-feedback)</span>
            </label>
            {useAgent && (mode === "pc" || mode === "img" || mode === "text") && (
              <label style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 8 }}>
                <input
                  type="checkbox"
                  checked={useLlmFallback}
                  disabled={running || !llmAvailable}
                  onChange={(e) => setUseLlmFallback(e.target.checked)}
                />
                <span>
                  LLM repair if cadrille fails
                  {!llmAvailable && (
                    <small style={{ color: "var(--err)", marginLeft: 6 }}>
                      (needs LLM_API_KEY)
                    </small>
                  )}
                </span>
              </label>
            )}
          </div>

          <div className="section">
            <h3>Generation</h3>
            <div className="params">
              <label>
                Max tokens
                <input type="number" min={64} max={4096} step={32}
                       value={maxTokens} disabled={running}
                       onChange={(e) => setMaxTokens(Number(e.target.value))} />
              </label>
              <label>
                Temperature
                <input type="number" min={0} max={2} step={0.05}
                       value={temperature} disabled={running}
                       onChange={(e) => setTemperature(Number(e.target.value))} />
              </label>
              {useAgent && (mode === "text" || mode === "pc" || mode === "img") && (
                <label>
                  Candidates (best-of-N)
                  <input type="number" min={1} max={5} step={1}
                         value={nCandidates} disabled={running}
                         onChange={(e) => setNCandidates(Number(e.target.value))} />
                </label>
              )}
              {useAgent && useLlmFallback && llmAvailable && (
                <label>
                  Max LLM repair rounds
                  <input type="number" min={0} max={5} step={1}
                         value={maxRounds} disabled={running}
                         onChange={(e) => setMaxRounds(Number(e.target.value))} />
                </label>
              )}
            </div>
          </div>

          <div className="section btn-row">
            {!running ? (
              <button className="btn" onClick={onRun} disabled={!canRun || !canRunMode}>
                Generate CAD
              </button>
            ) : (
              <button className="btn secondary" onClick={onCancel}>Cancel</button>
            )}
          </div>

          {/* Show Re-run button after any successful or failed generation */}
          {showRerunButton && (
            <div className="section">
              <button className="btn secondary"
                      onClick={onRerunExec}
                      disabled={running}
                      title="Run the code currently shown in the editor (after manual edits)">
                ▶ Re-run on edited code
              </button>
              <small style={{ color: "var(--text-dim)", display: "block", marginTop: 6 }}>
                Edit the code in the editor on the right, then click here to re-execute.
              </small>
            </div>
          )}

          {useAgent && (attempts.length > 0 || repairRound != null || candidateProgress) && (
            <AgentProgress
              attempts={attempts}
              currentRepairRound={repairRound}
              candidateProgress={candidateProgress}
            />
          )}
        </div>

        <div className="right">
          <div className="pane">
            <div className="pane-header">
              <h3>Generated CadQuery code</h3>
            </div>
            <div className="pane-body">
              <Editor
                height="100%"
                defaultLanguage="python"
                value={code}
                onChange={(v) => setCode(v ?? "")}
                theme="vs-dark"
                options={{
                  minimap: { enabled: false },
                  fontSize: 13,
                  fontFamily: "ui-monospace, Menlo, Consolas, monospace",
                  lineNumbers: "on",
                  scrollBeyondLastLine: false,
                  wordWrap: "on",
                  readOnly: state === "streaming" || state === "executing",
                }}
              />
            </div>
          </div>

          <div className="pane">
            <div className="pane-header">
              <h3>3D preview</h3>
              {stepUrl && (
                <div style={{ display: "flex", gap: 6 }}>
                  <a className="status" href={stlUrl} download>Download STL</a>
                  <a className="status" href={stepUrl} download>Download STEP</a>
                </div>
              )}
            </div>
            <div className="pane-body">
              {stlUrl ? (
                <STLViewer url={stlUrl} />
              ) : (
                <div className="placeholder">
                  {state === "executing"
                    ? "Executing CadQuery..."
                    : state === "streaming"
                    ? "Generating..."
                    : "Generate to see preview"}
                </div>
              )}
            </div>
            {finalReport && state === "ok" && (
              <div className="report-panel">
                <ReportSummary report={finalReport} />
              </div>
            )}
            {state === "error" && errorMsg && (
              <div className="error-box">{errorMsg}</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function ReportSummary({ report }: { report: GeometryReport }) {
  const m = report.metrics;
  return (
    <>
      {m.volume != null && (
        <div className="report-item">
          <span className="label">Volume:</span>
          <span className="value">{m.volume.toFixed(2)}</span>
        </div>
      )}
      {m.bbox && (
        <div className="report-item">
          <span className="label">BBox:</span>
          <span className="value">[{m.bbox.map((x) => x.toFixed(1)).join(", ")}]</span>
        </div>
      )}
      {m.n_solids != null && (
        <div className="report-item">
          <span className="label">Solids:</span>
          <span className="value">{m.n_solids}</span>
        </div>
      )}
      {m.chamfer_distance != null && (
        <div className="report-item">
          <span className="label">Chamfer:</span>
          <span className="value">{m.chamfer_distance.toFixed(4)}</span>
        </div>
      )}
      {report.warnings.length > 0 && (
        <div className="report-item">
          <span className="label" style={{ color: "var(--warn)" }}>
            {report.warnings.length} warning(s)
          </span>
        </div>
      )}
    </>
  );
}

function StatusBadge({ state }: { state: RunState }) {
  if (state === "idle") return <span className="status">Idle</span>;
  if (state === "streaming") return <span className="status streaming">Generating...</span>;
  if (state === "executing") return <span className="status streaming">Executing...</span>;
  if (state === "ok") return <span className="status ok">Done</span>;
  return <span className="status err">Error</span>;
}