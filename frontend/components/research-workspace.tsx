"use client";

import { ChangeEvent, useDeferredValue, useEffect, useMemo, useRef, useState, useTransition } from "react";
import { 
  ConfigPayload, 
  DatasetArtifact, 
  DatasetRecord, 
  emptySnapshot, 
  Notice, 
  ResearchSnapshot 
} from "../types/research";
import { toBase64 } from "../lib/utils";
import { Sidebar } from "./research/sidebar";
import { Composer } from "./research/composer";
import { MetricsGrid } from "./research/metrics-grid";
import { ResultsPanel } from "./research/results-panel";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
const EXAMPLE_QUERY =
  "Create a dataset of 25 students with Name, GradeLevel, AttendanceRate, MathScore, ScienceScore, and EnglishScore. Then analyze the correlation between attendance and academic performance, generate comparison charts, and research best practices for improving student attendance in schools.";

async function parseJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }

  return (await response.json()) as T;
}

// FastAPI errors arrive as {"detail": "..."} or a list of validation issues.
async function readErrorMessage(response: Response): Promise<string> {
  const text = await response.text();
  try {
    const body = JSON.parse(text) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg ?? JSON.stringify(d)).join("; ");
    }
  } catch {
    // not JSON: fall through to the raw text
  }
  return text || `Request failed with status ${response.status}`;
}

export function ResearchWorkspace() {
  const [config, setConfig] = useState<ConfigPayload | null>(null);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [selectedDatasetPath, setSelectedDatasetPath] = useState<string | null>(null);
  const [datasetRequest, setDatasetRequest] = useState("");
  const [lastGeneratedDataset, setLastGeneratedDataset] = useState<DatasetArtifact | null>(null);
  const [query, setQuery] = useState("");
  const [notice, setNotice] = useState<Notice | null>(null);
  const [statusText, setStatusText] = useState("Ready");
  const [activeTab, setActiveTab] = useState<"report" | "activity" | "dataset" | "artifacts">("report");
  const [researchState, setResearchState] = useState<ResearchSnapshot>(emptySnapshot);
  const [datasetPreview, setDatasetPreview] = useState<{ columns: string[]; data: any[] } | null>(null);
  const [isPreviewLoading, setIsPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [isBootstrapping, setIsBootstrapping] = useState(true);
  const [isGeneratingDataset, setIsGeneratingDataset] = useState(false);
  const [isUploadingDataset, setIsUploadingDataset] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [isResearching, setIsResearching] = useState(false);
  const [logOffset, setLogOffset] = useState(0);
  const [, startTransition] = useTransition();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const deferredReport = useDeferredValue(researchState.final_report);

  const selectedDataset = useMemo(() => {
    const lastGeneratedInRun = researchState.dataset_outputs?.[researchState.dataset_outputs.length - 1]?.path;
    const activePath = 
      lastGeneratedInRun ||
      researchState.selected_dataset_path || 
      selectedDatasetPath || 
      lastGeneratedDataset?.path;
    return datasets.find((dataset) => dataset.path === activePath) ?? null;
  }, [datasets, selectedDatasetPath, lastGeneratedDataset, researchState.selected_dataset_path, researchState.dataset_outputs]);

  useEffect(() => {
    void loadWorkspace();
  }, []);

  useEffect(() => {
    if (activeTab === "dataset") {
      const lastGeneratedInRun = researchState.dataset_outputs?.[researchState.dataset_outputs.length - 1]?.path;
      const pathToPreview = 
        lastGeneratedInRun ||
        researchState.selected_dataset_path || 
        selectedDatasetPath || 
        lastGeneratedDataset?.path;

      if (!pathToPreview) {
        setDatasetPreview(null);
        setPreviewError(null);
        return;
      }
      setIsPreviewLoading(true);
      setPreviewError(null);
      parseJson<{ columns: string[]; data: any[] }>(
        `/api/datasets/preview?path=${encodeURIComponent(pathToPreview)}`
      )
        .then(setDatasetPreview)
        .catch((err) => {
          setDatasetPreview(null);
          setPreviewError(err instanceof Error ? err.message : "Failed to load dataset preview.");
        })
        .finally(() => setIsPreviewLoading(false));
    }
  }, [activeTab, selectedDatasetPath, lastGeneratedDataset, researchState.selected_dataset_path, researchState.dataset_outputs]);

  async function loadWorkspace() {
    setIsBootstrapping(true);
    try {
      const payload = await parseJson<ConfigPayload>("/api/config");
      setConfig(payload);
      setDatasets(payload.datasets);
      setNotice(null);
    } catch (error) {
      setNotice({
        tone: "error",
        message: error instanceof Error ? error.message : "Failed to load the workspace.",
      });
    } finally {
      setIsBootstrapping(false);
    }
  }

  async function refreshDatasets() {
    const payload = await parseJson<{ datasets: DatasetRecord[]; sandbox_ready: boolean }>("/api/datasets");
    setDatasets(payload.datasets);
    setConfig((current) =>
      current
        ? {
            ...current,
            datasets: payload.datasets,
            dataset_count: payload.datasets.length,
            sandbox_ready: payload.sandbox_ready,
          }
        : current,
    );
  }

  async function handleGenerateDataset() {
    if (!datasetRequest.trim()) {
      setNotice({ tone: "error", message: "Describe the dataset you want to create first." });
      return;
    }

    setIsGeneratingDataset(true);
    setNotice(null);
    try {
      const payload = await parseJson<{
        dataset: DatasetArtifact | null;
        selected_dataset_path: string | null;
        datasets: DatasetRecord[];
        error_log: string[];
      }>("/api/datasets/generate", {
        method: "POST",
        body: JSON.stringify({
          request: datasetRequest.trim(),
          selected_dataset_path: selectedDatasetPath,
        }),
      });

      setDatasets(payload.datasets);
      setConfig((current) =>
        current
          ? {
              ...current,
              datasets: payload.datasets,
              dataset_count: payload.datasets.length,
            }
          : current,
      );
      if (!payload.dataset?.path) {
        // Nothing was created: say so and keep the current selection.
        throw new Error(payload.dataset?.note || "Dataset generation failed.");
      }
      setSelectedDatasetPath(payload.selected_dataset_path ?? null);
      setLastGeneratedDataset(payload.dataset);
      setNotice({
        tone: "success",
        message: `Dataset ready: ${payload.dataset.path.split(/[\\/]/).pop()}`,
      });
    } catch (error) {
      setNotice({
        tone: "error",
        message: error instanceof Error ? error.message : "Dataset generation failed.",
      });
    } finally {
      setIsGeneratingDataset(false);
    }
  }

  async function handleClearLogs() {
    setLogOffset(researchState.agent_log.length);
  }

  async function handleUploadDataset(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    setIsUploadingDataset(true);
    setNotice(null);
    try {
      const payload = await parseJson<{
        dataset: DatasetRecord;
        selected_dataset_path: string | null;
        datasets: DatasetRecord[];
        rag_chunks?: number;
        rag_error?: string;
      }>("/api/datasets/upload", {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          content_base64: await toBase64(file),
        }),
      });

      setDatasets(payload.datasets);
      // Documents (PDF/Word) go to document search; only tabular uploads
      // become the selected dataset.
      if (payload.selected_dataset_path) {
        setSelectedDatasetPath(payload.selected_dataset_path);
      }
      setConfig((current) =>
        current
          ? {
              ...current,
              datasets: payload.datasets,
              dataset_count: payload.datasets.length,
            }
          : current,
      );
      if (payload.rag_error) {
        setNotice({ tone: "error", message: `Uploaded ${payload.dataset.name}. ${payload.rag_error}` });
      } else if (payload.rag_chunks !== undefined) {
        setNotice({
          tone: "success",
          message: `Uploaded document: ${payload.dataset.name}. Indexed ${payload.rag_chunks} chunk(s) for document search.`,
        });
      } else {
        setNotice({
          tone: "success",
          message: `Uploaded dataset: ${payload.dataset.name}`,
        });
      }
    } catch (error) {
      setNotice({
        tone: "error",
        message: error instanceof Error ? error.message : "Dataset upload failed.",
      });
    } finally {
      setIsUploadingDataset(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      event.target.value = "";
    }
  }

  async function handleRunResearch() {
    if (!query.trim()) {
      setNotice({ tone: "error", message: "Write a research brief before running the workflow." });
      return;
    }

    setIsResearching(true);
    setActiveTab("activity");
    setStatusText("Planning the workflow...");
    setNotice(null);
    setLogOffset(0);
    setResearchState({
      ...emptySnapshot,
      query: query.trim(),
      selected_dataset_path: selectedDatasetPath,
      available_datasets: datasets.map((item) => item.path),
    });

    try {
      const response = await fetch(`${API_BASE}/api/research/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query: query.trim(),
          selected_dataset_path: selectedDatasetPath,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(await readErrorMessage(response));
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      
      // Store log timestamps locally to avoid re-render shift
      const logTimestamps: Record<number, string> = {};

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });

        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.trim()) {
            continue;
          }

          const event = JSON.parse(line) as {
            type: "start" | "update" | "complete" | "error";
            node?: string;
            message?: string;
            snapshot: ResearchSnapshot;
          };

          // Attach timestamps to new logs
          event.snapshot.agent_log = event.snapshot.agent_log.map((msg, idx) => {
            if (!logTimestamps[idx]) {
              logTimestamps[idx] = new Date().toLocaleTimeString([], { hour12: false });
            }
            return `[${logTimestamps[idx]}] ${msg}`;
          });

          startTransition(() => {
            setResearchState(event.snapshot);
            // Sync selector if agent auto-detected a dataset
            if (event.snapshot.selected_dataset_path && !selectedDatasetPath) {
              setSelectedDatasetPath(event.snapshot.selected_dataset_path);
            }
          });

          if (event.type === "start") {
            setStatusText("Running agents...");
          }

          if (event.type === "update") {
            setStatusText(`${event.node ?? "Agent"} finished`);
          }

          if (event.type === "complete") {
            setStatusText("Research complete");
            setActiveTab("report");
          }

          if (event.type === "error") {
            setStatusText("Research stopped with an error");
            setNotice({
              tone: "error",
              message: event.message ?? "The API stream reported an error.",
            });
            setActiveTab("activity");
          }
        }

        if (done) {
          break;
        }
      }
    } catch (error) {
      setNotice({
        tone: "error",
        message: error instanceof Error ? error.message : "Research failed.",
      });
      setStatusText("Research failed");
    } finally {
      setIsResearching(false);
      await refreshDatasets().catch(() => undefined);
    }
  }

  return (
    <div className={`workspace-shell ${sidebarOpen ? 'sidebar-expanded' : ''}`}>
      <button 
        className="mobile-toggle" 
        onClick={() => setSidebarOpen(!sidebarOpen)}
        aria-label="Toggle Sidebar"
      >
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <line x1="3" y1="12" x2="21" y2="12" />
          <line x1="3" y1="6" x2="21" y2="6" />
          <line x1="3" y1="18" x2="21" y2="18" />
        </svg>
      </button>

      {notice && (
        <div className={`toast-notification ${notice.tone}`} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '1rem 1.5rem', background: 'var(--surface-container-high)', border: `1px solid ${notice.tone === 'error' ? 'var(--error)' : 'var(--success)'}`, borderRadius: '8px', boxShadow: '0 10px 30px rgba(0,0,0,0.5)', gap: '1rem' }}>
          <div className="toast-content" style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flex: 1 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', color: notice.tone === 'error' ? 'var(--error)' : 'var(--mint)' }}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                {notice.tone === 'success' ? (
                  <>
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
                    <polyline points="22 4 12 14.01 9 11.01" />
                  </>
                ) : (
                  <>
                    <circle cx="12" cy="12" r="10" />
                    <line x1="12" y1="8" x2="12" y2="12" />
                    <line x1="12" y1="16" x2="12.01" y2="16" />
                  </>
                )}
              </svg>
            </div>
            <span style={{ fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)', lineHeight: 1.4 }}>{notice.message}</span>
          </div>
          <button className="toast-close" onClick={() => setNotice(null)} style={{ background: 'transparent', border: 'none', color: 'var(--text-secondary)', fontSize: '1.25rem', cursor: 'pointer', padding: '0', display: 'flex', alignItems: 'center', justifyContent: 'center', transition: 'color 0.2s' }} onMouseOver={(e) => e.currentTarget.style.color = '#fff'} onMouseOut={(e) => e.currentTarget.style.color = 'var(--text-secondary)'}>&times;</button>
        </div>
      )}

      <Sidebar 
        sidebarOpen={sidebarOpen}
        setSidebarOpen={setSidebarOpen}
        datasetRequest={datasetRequest}
        setDatasetRequest={setDatasetRequest}
        isGeneratingDataset={isGeneratingDataset}
        onGenerateDataset={handleGenerateDataset}
        isUploadingDataset={isUploadingDataset}
        onUploadDataset={handleUploadDataset}
        fileInputRef={fileInputRef}
        selectedDatasetPath={selectedDatasetPath}
        setSelectedDatasetPath={setSelectedDatasetPath}
        datasets={datasets}
        lastGeneratedDataset={lastGeneratedDataset}
      />

      {sidebarOpen && (
        <div 
          className="sidebar-backdrop" 
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <main className="main-stage">
        <section className="hero">
          <p className="eyebrow">Local Research Workspace</p>
          <h1>Multi-Agent Research Assistant</h1>
          <p className="hero-copy">
            A cleaner research surface for planning, dataset generation, retrieval, and Python execution on your machine.
          </p>
          <div className="chip-row">
            <span
              className="chip"
              title={
                config?.llm_fallback_models?.length
                  ? `When its tokens run out: ${config.llm_fallback_models.join(", then ")}`
                  : undefined
              }
            >
              {config?.llm_model ?? "Model loading"}
              {config?.llm_fallback_models?.length ? ` + ${config.llm_fallback_models.length} backup` : ""}
            </span>
            <span className="chip">{config?.embedding_model ?? "Embeddings loading"}</span>
            <span className="chip">{selectedDataset?.name ?? "Auto-detect dataset"}</span>
            <span className="chip">{statusText}</span>
          </div>
        </section>

        <Composer 
          query={query}
          setQuery={setQuery}
          exampleQuery={EXAMPLE_QUERY}
          isResearching={isResearching}
          isBootstrapping={isBootstrapping}
          onRun={handleRunResearch}
        />

        <MetricsGrid researchState={researchState} />

        <ResultsPanel 
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          researchState={{
            ...researchState,
            agent_log: researchState.agent_log.slice(logOffset)
          }}
          deferredReport={deferredReport}
          datasetPreview={datasetPreview}
          isPreviewLoading={isPreviewLoading}
          previewError={previewError}
          onClearLogs={handleClearLogs}
          apiBase={API_BASE}
        />
      </main>
    </div>
  );
}
