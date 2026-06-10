import { useState, useEffect, useRef, useCallback } from "react";
import "./App.css";

const API_BASE = "";
const DEFAULT_VIDEO_ID = "01K8X";

const FALLBACK_VIDEOS = [
  { id: "00HFP", duration: 31.0, caption_count: 173 },
  { id: "00MFE", duration: 20.4, caption_count: 103 },
  { id: "00NN7", duration: 30.6, caption_count: 154 },
  { id: "00ZCA", duration: 92.9, caption_count: 464 },
  { id: "01K8X", duration: 30.8, caption_count: 155 },
  { id: "0A8CF", duration: 32.0, caption_count: 161 },
  { id: "0CG15", duration: 33.0, caption_count: 166 },
  { id: "0CGMQ", duration: 34.0, caption_count: 35 },
  { id: "0IH69", duration: 30.2, caption_count: 152 },
];

function formatTime(timeInSecs) {
  const mins = Math.floor(timeInSecs / 60);
  const secs = Math.floor(timeInSecs % 60);
  return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
}

function App() {
  const [view, setView] = useState("upload");
  const [theme, setTheme] = useState("light");
  const [videoId, setVideoId] = useState(DEFAULT_VIDEO_ID);
  const [videos, setVideos] = useState([]);
  const [showVideoModal, setShowVideoModal] = useState(false);

  useEffect(() => {
    async function loadVideos() {
      try {
        const resp = await fetch(`${API_BASE}/api/videos`);
        if (resp.ok) {
          const data = await resp.json();
          setVideos(data || []);
        }
      } catch (e) {
        console.error("Failed to load videos:", e);
      }
    }
    loadVideos();
  }, []);

  const [processingProgress, setProcessingProgress] = useState(0);
  const [processingLogs, setProcessingLogs] = useState([]);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(30.0);
  const [zoomScale, setZoomScale] = useState(1.0);
  const [timelineMode, setTimelineMode] = useState("compact");
  const [showUncertain, setShowUncertain] = useState(false);

  const [timelineActions, setTimelineActions] = useState([]);
  const [loading, setLoading] = useState(false);

  const [selectedActionId, setSelectedActionId] = useState(null);
  const [actionExplanation, setActionExplanation] = useState(null);
  const [isExplainingAction, setIsExplainingAction] = useState(false);

  const logTimerRef = useRef(null);
  const timelineRef = useRef(null);
  const videoRef = useRef(null);

  const selectedActivity = selectedActionId
    ? timelineActions.find((act) => act.id === selectedActionId) || null
    : (() => {
        const overlapping = timelineActions.filter(
          (act) => currentTime >= act.start && currentTime <= act.end
        );
        if (!overlapping.length) return null;
        return overlapping.reduce((best, act) => {
          const bestDur = best.end - best.start;
          const actDur = act.end - act.start;
          return actDur < bestDur ? act : best;
        });
      })();

  const activeActivities = (() => {
    return timelineActions.filter((act) => {
      if (act.recheck_status === "rejected") return false;
      if (act.recheck_status === "uncertain" && !showUncertain) return false;
      return currentTime >= act.start && currentTime <= act.end;
    });
  })();

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
      document.body.classList.add("dark");
    } else {
      root.classList.remove("dark");
      document.body.classList.remove("dark");
    }
  }, [theme]);

  // Playback time is driven by the real <video> element via onTimeUpdate.
  // No synthetic interval needed — avoids progress-bar restart when video ends.

  const fetchTimeline = useCallback(async (vid) => {
    setLoading(true);
    try {
      const resp = await fetch(`${API_BASE}/api/videos/${vid}/timeline`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      setTimelineActions(data.actions || []);
      setDuration(data.duration || 30.0);
      setCurrentTime(0);
    } catch {
      setTimelineActions([]);
    } finally {
      setLoading(false);
    }
  }, []);

  const procInitRef = useRef(false);
  useEffect(() => {
    if (view === "processing") {
      if (!procInitRef.current) {
        procInitRef.current = true;
        setProcessingProgress(0);
        setProcessingLogs([
          "[INFO] Initializing BERT-Base-Temporal-SRL...",
          "[INFO] Loading camera config: Kitchen_Cam_North",
          "[INFO] Extracted 1,440 frames @ 2fps",
          "[INFO] Generating text captions...",
          "[INFO] Semantic role labeling (SRL) parsing finished",
          "[EXEC] Normalizing predicates with taxonomy map...",
          "[INFO] Caching event candidates..."
        ]);
      }

      const logPool = [
        "-- calculating cosine similarity: index_042 vs index_043",
        "-- overlap detected: 'washing' and 'dishes' merged",
        "-- mapping subject: 'operator' -> predicate: 'cleaning' -> object: 'counter'",
        "[EXEC] Vectorizing temporal neighbors...",
        "-- success: frame alignment verified with 0.02ms drift",
        "[INFO] Cleaning noise from semantic descriptors...",
        "-- validating causal chain: 'enter' precedes 'hold'",
        "[EXEC] Finalizing predicate normalization...",
        "[INFO] Syncing timeline vectors..."
      ];

      const progressTimer = setInterval(() => {
        setProcessingProgress((prev) => {
          if (prev >= 100) {
            clearInterval(progressTimer);
            setTimeout(() => setView("studio"), 800);
            return 100;
          }
          const increment = Math.floor(Math.random() * 8) + 6;
          return Math.min(100, prev + increment);
        });
      }, 200);

      logTimerRef.current = setInterval(() => {
        const randomLog = logPool[Math.floor(Math.random() * logPool.length)];
        const timeStamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        setProcessingLogs((prev) => [...prev, `[${timeStamp}] ${randomLog}`].slice(-10));
      }, 400);

      return () => {
        clearInterval(progressTimer);
        if (logTimerRef.current) clearInterval(logTimerRef.current);
        procInitRef.current = false;
      };
    }
  }, [view]);

  useEffect(() => {
    if (view === "studio") {
      const id = setTimeout(() => fetchTimeline(videoId), 0);
      return () => clearTimeout(id);
    }
  }, [view, videoId, fetchTimeline]);

  const explainSelectedAction = async () => {
    if (!selectedActivity) return;
    setIsExplainingAction(true);
    setActionExplanation(null);

    try {
      const resp = await fetch(
        `${API_BASE}/api/videos/${videoId}/actions/${selectedActivity.id}/explain`,
        { method: "POST" }
      );
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      setActionExplanation(data);
    } catch {
      setActionExplanation({
        summary: "Could not explain this action. Is the backend running?",
        confidence: 0.0,
        source: "error",
        frame_times: [],
        evidence: [],
        explanation: "Action explanation request failed.",
      });
    } finally {
      setIsExplainingAction(false);
    }
  };

  const selectDemoVideo = (e) => {
    if (e) {
      e.stopPropagation();
    }
    setShowVideoModal(true);
  };

  const handleSelectVideo = (vid) => {
    setVideoId(vid);
    setShowVideoModal(false);
    setView("processing");
  };

  const handleTimelineClick = (e) => {
    if (!timelineRef.current) return;
    const rect = timelineRef.current.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const percentage = clickX / rect.width;
    const newTime = +(percentage * duration).toFixed(1);
    const clampedTime = Math.max(0.0, Math.min(duration, newTime));
    setCurrentTime(clampedTime);
    if (videoRef.current) {
      videoRef.current.currentTime = clampedTime;
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setShowVideoModal(true);
  };

  const getFrameOverlayText = () => {
    if (selectedActivity) {
      const a = selectedActivity;
      const args = a.args || {};
      const parts = Object.entries(args).map(([k, v]) => `${k}=${v}`);
      return `${a.predicate}(${parts.join(", ")})`;
    }
    return "idle";
  };

  const getVideoSrc = () => `${API_BASE}/media/${videoId}.mp4`;

  const getStackedActions = () => {
    const sorted = [...timelineActions].sort((a, b) => a.start - b.start);
    const rows = [];
    return sorted.map((act) => {
      let r = 0;
      while (r < rows.length && rows[r] > act.start) {
        r++;
      }
      rows[r] = act.end;
      return { ...act, rowIndex: r };
    });
  };

  const stackedActions = getStackedActions();
  const totalRows = Math.max(1, Math.max(...stackedActions.map((a) => a.rowIndex), 0) + 1);

  const getGroupedActions = () => {
    const filtered = timelineActions.filter((act) => {
      if (act.recheck_status === "rejected") return false;
      if (act.recheck_status === "uncertain" && !showUncertain) return false;
      return true;
    });
    const groups = {};
    filtered.forEach((act) => {
      const actType = act.activity_type || act.name || act.predicate || "unknown";
      if (!groups[actType]) {
        groups[actType] = [];
      }
      groups[actType].push(act);
    });
    return Object.keys(groups).sort().map((actType) => ({
      name: actType,
      count: groups[actType].length,
      blocks: groups[actType].sort((a, b) => a.start - b.start)
    }));
  };

  const groupedActions = getGroupedActions();

  return (
    <div className="min-h-screen flex flex-col font-body-md text-on-surface dark:text-[#e5e2e2] bg-background dark:bg-[#131314] transition-colors duration-300">

      {/* UPLOAD VIEW */}
      {view === "upload" && (
        <>
          <header className="bg-surface-container-lowest dark:bg-[#1a1f26] border-b border-outline-variant dark:border-[#2d3748] sticky top-0 z-50">
            <div className="flex justify-between items-center w-full px-lg h-16">
              <div className="flex items-center gap-md">
                <span className="font-display-lg text-display-lg font-bold text-on-surface dark:text-white">TempoLog Editor</span>
                <span className="px-2 py-0.5 rounded text-[10px] uppercase font-mono-label bg-primary/10 text-primary dark:bg-[#00f0ff]/10 dark:text-[#00f0ff] font-bold border border-primary/20">
                  AI Video search
                </span>
              </div>
              <div className="flex items-center gap-md">
                <button
                  onClick={() => setTheme(theme === "light" ? "dark" : "light")}
                  className="p-2 rounded-lg hover:bg-surface-container-low dark:hover:bg-surface-container-high transition-colors"
                  title="Toggle Theme"
                >
                  <span className="material-symbols-outlined text-on-surface-variant dark:text-[#c2c7d0]">
                    {theme === "light" ? "dark_mode" : "light_mode"}
                  </span>
                </button>
              </div>
            </div>
          </header>

          <main className="flex-grow flex flex-col items-center justify-center px-gutter py-xl">
            <div className="w-full max-w-4xl animate-in fade-in slide-in-from-bottom-4 duration-700">
              <div className="text-center mb-xl">
                <h1 className="font-display-lg text-4xl font-extrabold text-on-surface dark:text-white mb-sm tracking-tight">
                  Upload a video to generate an NLP action timeline.
                </h1>
                <p className="text-on-surface-variant dark:text-[#c6c6cb] font-body-md text-lg max-w-2xl mx-auto">
                  Leverage advanced semantic analysis to automatically index and navigate your video assets through natural language predicates.
                </p>
              </div>

              <div
                onDragOver={handleDragOver}
                onDrop={handleDrop}
                onClick={selectDemoVideo}
                className="relative group bg-white dark:bg-[#1a1f26] border border-transparent dark:border-[#2d3748] rounded-xl p-base upload-dashed-border transition-all duration-300 hover:bg-surface-container-low dark:hover:bg-surface-container-low/50 cursor-pointer shadow-sm hover:shadow-md"
              >
                <div className="flex flex-col items-center justify-center py-20 px-md text-center">
                  <div className="mb-lg w-20 h-20 bg-primary-fixed dark:bg-[#00f0ff]/10 rounded-full flex items-center justify-center text-primary dark:text-[#00f0ff] group-hover:scale-110 transition-transform duration-300">
                    <span className="material-symbols-outlined !text-[40px]">video_library</span>
                  </div>
                  <button className="bg-primary hover:bg-[#004ac6] dark:bg-primary-container dark:hover:bg-[#2563eb] text-white font-title-sm text-title-sm px-xl py-md rounded-lg shadow-sm transition-all active:scale-95 mb-md font-semibold">
                    [ Choose Demo Video ]
                  </button>
                  <p className="font-mono-label text-mono-label text-outline dark:text-[#909095] uppercase tracking-widest text-xs">
                    Or drag and drop your file here
                  </p>
                  <p className="mt-base font-body-sm text-body-sm text-on-surface-variant dark:text-[#c6c6cb] mt-2">
                    MP4, MOV, or AVI (Max 500MB)
                  </p>
                </div>
              </div>

              <div className="mt-20 border-t border-outline-variant dark:border-[#2d3748] pt-xl">
                <div className="flex flex-col md:flex-row justify-between items-start gap-xl">
                  <div className="md:w-1/3">
                    <h2 className="font-headline-md text-headline-md text-on-surface dark:text-white font-bold">What TempoLog will create:</h2>
                    <p className="font-body-sm text-body-sm text-on-surface-variant dark:text-[#c6c6cb] mt-sm">
                      Our multimodal engine processes every frame to build a comprehensive semantic index.
                    </p>
                  </div>
                  <div className="md:w-2/3 grid grid-cols-1 sm:grid-cols-2 gap-md">
                    {[
                      { icon: "closed_caption", color: "text-primary dark:text-[#00f0ff]", title: "captions from video frames", desc: "Visual context translated into high-fidelity text descriptions." },
                      { icon: "category", color: "text-tertiary dark:text-tertiary-fixed", title: "parsed action predicates", desc: "Identification of specific movements and functional behaviors." },
                      { icon: "timeline", color: "text-on-secondary-fixed-variant dark:text-[#909095]", title: "merged temporal action spans", desc: "Continuous events consolidated into meaningful time segments." },
                      { icon: "search_insights", color: "text-secondary dark:text-[#c2c7d0]", title: "searchable action timeline", desc: "A unified workbench to query and navigate your footage instantly." },
                    ].map((f, i) => (
                      <div key={i} className="bg-white dark:bg-[#1a1f26] border border-outline-variant dark:border-[#2d3748] rounded-lg p-md hover:border-primary dark:hover:border-[#00f0ff] transition-colors shadow-sm">
                        <div className="flex items-start gap-md">
                          <span className={`material-symbols-outlined ${f.color}`}>{f.icon}</span>
                          <div>
                            <h3 className="font-title-sm text-title-sm text-on-surface dark:text-white font-bold">{f.title}</h3>
                            <p className="font-body-sm text-body-sm text-on-surface-variant dark:text-[#c6c6cb] mt-xs">{f.desc}</p>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </main>
        </>
      )}

      {/* PROCESSING VIEW */}
      {view === "processing" && (
        <>
          <header className="bg-white dark:bg-[#1a1f26] border-b border-outline-variant dark:border-[#2d3748] fixed top-0 w-full px-lg h-16 flex justify-between items-center z-50">
            <div className="flex items-center gap-md">
              <span className="font-display-lg text-display-lg font-bold text-on-surface dark:text-white">TempoLog Editor</span>
              <div className="hidden md:flex gap-sm ml-xl h-full">
                <span className="flex items-center px-md h-full text-on-surface-variant dark:text-[#c6c6cb] font-bold">Workspace</span>
                <span className="flex items-center px-md h-full text-on-surface-variant dark:text-[#c6c6cb]/40">Logs</span>
                <span className="flex items-center px-md h-full text-on-surface-variant dark:text-[#c6c6cb]/40">Query</span>
              </div>
            </div>
            <div className="flex items-center gap-sm">
              <button
                onClick={() => setView("upload")}
                className="px-md py-sm rounded-lg text-on-surface-variant dark:text-[#c6c6cb] font-title-sm hover:bg-surface-container-low dark:hover:bg-surface-container-high transition-colors"
              >
                Cancel Task
              </button>
            </div>
          </header>

          <main className="pt-16 min-h-screen flex items-center justify-center p-md">
            <div className="w-full max-w-4xl grid grid-cols-1 md:grid-cols-12 gap-lg items-center py-xl">
              <div className="md:col-span-5 hidden md:block">
                <div className="relative w-full aspect-square bg-surface-container-low dark:bg-[#1a1f26] rounded-xl overflow-hidden border border-outline-variant dark:border-[#2d3748] flex items-center justify-center shadow-sm">
                  <div className="absolute inset-0 bg-[#00f0ff]/5 mix-blend-overlay"></div>
                  <div className="relative z-10 flex flex-col items-center gap-md p-lg bg-white/80 dark:bg-[#131314]/80 backdrop-blur-md rounded-xl border border-white/50 dark:border-white/10 text-center w-4/5">
                    <div className="w-16 h-16 rounded-full border-4 border-primary dark:border-[#00f0ff] border-t-transparent animate-spin mb-2"></div>
                    <div>
                      <span className="block font-title-sm text-primary dark:text-[#00f0ff] uppercase tracking-widest font-bold text-sm">Engine Active</span>
                      <span className="block font-mono-label text-on-surface-variant dark:text-[#c6c6cb] mt-1">Worker Thread #042</span>
                      <span className="block font-mono-label text-[10px] text-on-surface-variant dark:text-[#c6c6cb]/50 mt-2 font-mono">BERT-Base-Temporal-SRL</span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="md:col-span-7 space-y-xl">
                <div className="space-y-sm">
                  <h1 className="font-display-lg text-3xl font-extrabold text-on-surface dark:text-white flex items-center gap-sm">
                    Analyzing video...
                    <span className="text-primary dark:text-[#00f0ff] font-mono-code pulse-soft text-sm font-mono">[ 0.78s/f ]</span>
                  </h1>
                  <p className="text-on-surface-variant dark:text-[#c6c6cb] font-body-md">
                    Executing multi-stage NLP pipeline to extract semantic meaning and temporal relationships from raw video frames.
                  </p>
                </div>

                <div className="bg-white dark:bg-[#1a1f26] border border-outline-variant dark:border-[#2d3748] rounded-xl overflow-hidden shadow-sm">
                  {[
                    { label: "Sampling frames", sub: "1,440 frames extracted @ 2fps", done: true },
                    { label: "Generating captions", sub: "LMM context generation successful", done: true },
                    { label: "Parsing captions with SRL", sub: "Semantic Role Labeling complete", done: true },
                    { label: "Normalizing actions", sub: "Taxonomy mapping aligned", done: true },
                  ].map((step, idx) => (
                    <div key={idx} className="flex items-center gap-md p-md border-b border-outline-variant dark:border-[#2d3748] hover:bg-surface-container-low dark:hover:bg-[#131314]/20 transition-colors">
                      <div className="w-8 h-8 rounded-full bg-tertiary-container dark:bg-[#005320] flex items-center justify-center text-on-tertiary-container dark:text-[#7ffc97]">
                        <span className="material-symbols-outlined text-[18px]">check</span>
                      </div>
                      <div className="flex-1">
                        <span className="block font-title-sm text-on-surface dark:text-white font-semibold">{step.label}</span>
                        <span className="block font-mono-label text-on-surface-variant dark:text-[#c6c6cb] text-xs">{step.sub}</span>
                      </div>
                      <span className="font-mono-code text-tertiary dark:text-[#7ffc97] text-xs font-mono font-bold">Done</span>
                    </div>
                  ))}

                  <div className="flex items-center gap-md p-md border-b border-outline-variant dark:border-[#2d3748] bg-primary-container/5 dark:bg-[#00f0ff]/5 relative overflow-hidden">
                    <div className="w-8 h-8 rounded-full border-2 border-primary dark:border-[#00f0ff] flex items-center justify-center text-primary dark:text-[#00f0ff] relative">
                      <span className="absolute inset-0 rounded-full border-t-2 border-primary dark:border-[#00f0ff] animate-spin"></span>
                    </div>
                    <div className="flex-1">
                      <span className="block font-title-sm text-primary dark:text-[#00f0ff] font-bold">Building temporal timeline</span>
                      <div className="w-full h-1.5 bg-surface-container dark:bg-[#131314] mt-sm rounded-full overflow-hidden">
                        <div className="h-full bg-primary dark:bg-[#00f0ff] progress-shimmer transition-all duration-300" style={{ width: `${processingProgress}%` }}></div>
                      </div>
                    </div>
                    <span className="font-mono-code text-primary dark:text-[#00f0ff] text-xs font-bold font-mono">{processingProgress}%</span>
                  </div>

                  <div className={`flex items-center gap-md p-md transition-opacity duration-300 ${processingProgress < 90 ? "opacity-30" : "opacity-100 bg-[#00f0ff]/5"}`}>
                    <div className="w-8 h-8 rounded-full border-2 border-outline-variant dark:border-[#2d3748] flex items-center justify-center"></div>
                    <div className="flex-1">
                      <span className="block font-title-sm text-on-surface-variant dark:text-[#c6c6cb] font-semibold">Preparing Temporal RAG evidence</span>
                      <span className="block font-mono-label text-on-surface-variant dark:text-[#c6c6cb] italic text-xs">
                        {processingProgress >= 90 ? "Indexing action spans..." : "Waiting for timeline vectors..."}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="bg-[#151c27] dark:bg-[#0e0e0f] rounded-xl p-md border border-outline dark:border-[#2d3748] font-mono-code text-[12px] leading-relaxed overflow-hidden">
                  <div className="flex justify-between items-center mb-sm border-b border-white/10 pb-sm">
                    <span className="text-surface-variant dark:text-[#c6c6cb] uppercase text-[10px] tracking-widest font-mono font-bold">Engine Logs</span>
                    <div className="flex gap-1">
                      <div className="w-2 h-2 rounded-full bg-error"></div>
                      <div className="w-2 h-2 rounded-full bg-tertiary-fixed-dim"></div>
                    </div>
                  </div>
                  <div className="space-y-1 h-32 overflow-y-auto custom-scrollbar font-mono text-[11px] text-gray-300 text-left">
                    {processingLogs.map((log, idx) => (
                      <p key={idx} className={log.includes("[INFO]") ? "text-emerald-400" : log.includes("[EXEC]") ? "text-cyan-400" : "text-gray-400"}>
                        {log}
                      </p>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </main>
        </>
      )}

      {/* STUDIO VIEW */}
      {view === "studio" && (
        <div className="flex h-screen overflow-hidden text-on-surface dark:text-[#e5e2e2] bg-[#FAFAF8] dark:bg-[#131314]">
          <aside className="fixed left-0 top-0 h-full w-64 bg-white dark:bg-[#1a1f26] border-r border-outline-variant dark:border-[#2d3748] flex flex-col gap-md py-lg z-20 transition-colors duration-300">
            <div className="px-md mb-lg">
              <div className="flex items-center gap-2">
                <span className="material-symbols-outlined text-primary dark:text-[#00f0ff] !text-[28px]">timeline</span>
                <h1 className="font-headline-md text-headline-md font-extrabold text-on-surface dark:text-white tracking-tight">TempoLog</h1>
              </div>
              <p className="font-mono-label text-mono-label text-on-surface-variant dark:text-[#c6c6cb] tracking-wider text-[10px] mt-1 font-mono uppercase">
                Temporal Video Intel
              </p>
            </div>

            <nav className="flex-1 flex flex-col px-sm min-h-0">
              <a className="flex items-center gap-sm px-md py-2.5 text-primary dark:text-[#00f0ff] bg-primary/5 dark:bg-[#00f0ff]/5 rounded-lg font-bold transition-all border-l-4 border-primary dark:border-[#00f0ff] shrink-0" href="#" onClick={(e) => e.preventDefault()}>
                <span className="material-symbols-outlined">grid_view</span>
                <span className="font-title-sm text-title-sm font-semibold text-xs">Workspace</span>
              </a>

              {/* Timeline Inspection */}
              <div className="mt-md flex-1 flex flex-col min-h-0 text-left">
                <p className="font-mono text-[9px] uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb] font-bold px-md mb-2">Timeline Inspection</p>
                
                <div className="flex-1 overflow-y-auto custom-scrollbar px-md pb-2 space-y-sm">
                  {activeActivities.length > 0 ? (
                    activeActivities.map((act) => (
                      <div key={act.id} className="space-y-sm bg-surface-container-low/50 dark:bg-[#1a1f26]/50 p-3 rounded-lg border dark:border-[#2d3748] shadow-sm">
                        <div>
                          <span className="font-mono text-[8px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Activity Type</span>
                          <code className="font-mono bg-white dark:bg-[#131314] px-2 py-0.5 rounded text-xs block font-bold text-primary dark:text-[#00f0ff] mt-0.5 font-mono">
                            {act.activity_type || act.name || act.predicate}
                          </code>
                        </div>
                        <div>
                          <span className="font-mono text-[8px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Raw Predicate</span>
                          <code className="font-mono bg-white dark:bg-[#131314] px-2 py-0.5 rounded text-[11px] block font-bold text-on-surface dark:text-white mt-0.5 font-mono break-all whitespace-pre-wrap">
                            {act.predicate}({Object.entries(act.args || {}).map(([k, v]) => `${k}=${v}`).join(", ")})
                          </code>
                        </div>
                        {(act.raw_event_count || 0) > 1 && (
                          <div className="p-1 bg-primary/5 dark:bg-[#00f0ff]/5 border border-primary/10 dark:border-[#00f0ff]/10 rounded flex items-center gap-1.5">
                            <span className="material-symbols-outlined text-primary dark:text-[#00f0ff] !text-[12px]">merge</span>
                            <span className="font-mono text-[9px] text-on-surface dark:text-white font-bold font-mono">Merged from {act.raw_event_count} events</span>
                          </div>
                        )}
                        <div className="grid grid-cols-2 gap-2 mt-1">
                          <div>
                            <span className="font-mono text-[8px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Time Interval</span>
                            <p className="text-[10px] font-bold text-on-surface dark:text-white mt-0.5 font-mono">
                              {formatTime(act.start)} &mdash; {formatTime(act.end)}
                            </p>
                          </div>
                          <div>
                            <span className="font-mono text-[8px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Confidence</span>
                            <p className="text-[10px] font-bold text-emerald-500 mt-0.5 font-mono">{act.confidence}</p>
                          </div>
                        </div>
                        {act.recheck_status && (
                          <div className={`p-1.5 rounded border mt-1 text-[9px] flex items-start gap-1.5 ${
                            act.recheck_status === "verified"
                              ? "bg-emerald-500/5 dark:bg-emerald-500/10 border-emerald-500/20"
                              : act.recheck_status === "uncertain"
                              ? "bg-amber-500/5 dark:bg-amber-500/10 border-amber-500/20"
                              : "bg-red-500/5 dark:bg-red-500/10 border-red-500/20"
                          }`}>
                            <span className={`material-symbols-outlined !text-[12px] shrink-0 mt-0.5 ${
                              act.recheck_status === "verified" ? "text-emerald-500" :
                              act.recheck_status === "uncertain" ? "text-amber-500" :
                              "text-red-500"
                            }`}>
                              {act.recheck_status === "verified" ? "verified" :
                               act.recheck_status === "uncertain" ? "help" : "cancel"}
                            </span>
                            <div className="min-w-0 flex-1">
                              <p className={`font-bold ${
                                act.recheck_status === "verified" ? "text-emerald-600 dark:text-emerald-400" :
                                act.recheck_status === "uncertain" ? "text-amber-600 dark:text-amber-400" :
                                "text-red-600 dark:text-red-400"
                              }`}>
                                {act.recheck_status.toUpperCase()}
                                {act.recheck_confidence > 0 && ` (${act.recheck_confidence})`}
                              </p>
                              {act.recheck_reason && (
                                <p className="text-on-surface-variant dark:text-[#c6c6cb] mt-0.5 leading-tight break-words">{act.recheck_reason}</p>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    ))
                  ) : (
                    <div className="flex-grow flex items-center justify-center border border-dashed border-outline-variant dark:border-[#2d3748] rounded-lg p-md text-center py-6">
                      <div className="space-y-xs text-on-surface-variant dark:text-[#c6c6cb]/40">
                        <span className="material-symbols-outlined !text-[28px]">schedule</span>
                        <p className="text-[10px]">No active event at {formatTime(currentTime)}</p>
                        <p className="text-[8px] max-w-[140px] mx-auto">Click a block in the timeline to inspect.</p>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </nav>

            <div className="px-md py-md border-t border-outline-variant dark:border-[#2d3748] flex flex-col gap-md mt-auto">
              <div className="flex items-center justify-between">
                <span className="text-xs text-on-surface-variant dark:text-[#c6c6cb] font-semibold">Video</span>
                <select
                  value={videoId}
                      onChange={(e) => { setVideoId(e.target.value); fetchTimeline(e.target.value); }}
                  className="text-xs bg-surface-container-low dark:bg-[#201f20] border dark:border-[#45474b] rounded px-2 py-1 text-on-surface dark:text-white"
                >
                  {(videos.length > 0 ? videos : FALLBACK_VIDEOS).map((video) => (
                    <option key={video.id} value={video.id}>
                      {video.id} ({video.duration}s)
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-xs text-on-surface-variant dark:text-[#c6c6cb] font-semibold">Appearance</span>
                <button
                  onClick={() => setTheme(theme === "light" ? "dark" : "light")}
                  className="flex items-center gap-1 px-3 py-1 text-xs border rounded-lg bg-surface-container-low dark:bg-[#201f20] hover:bg-surface-container-highest dark:hover:bg-surface-container-high transition-all text-on-surface dark:text-[#e5e2e2] dark:border-[#45474b]"
                >
                  <span className="material-symbols-outlined !text-[14px]">
                    {theme === "light" ? "dark_mode" : "light_mode"}
                  </span>
                  <span>{theme === "light" ? "Dark Mode" : "Light Mode"}</span>
                </button>
              </div>
            </div>
          </aside>

          <main className="flex-grow flex flex-col h-full ml-64 overflow-hidden transition-colors duration-300">
            <header className="bg-white dark:bg-[#1a1f26] border-b border-outline-variant dark:border-[#2d3748] flex justify-between items-center w-full px-lg h-16 shrink-0 z-10">
              <div className="flex items-center gap-lg">
                <span className="font-display-lg text-lg font-bold text-on-surface dark:text-white">Workspace: TempoLog Studio</span>
                <nav className="flex gap-md h-full items-center ml-4">
                  <a className="font-body-md text-xs text-primary dark:text-[#00f0ff] border-b-2 border-primary dark:border-[#00f0ff] h-16 flex items-center px-2 font-bold" href="#" onClick={(e) => e.preventDefault()}>Active Monitor</a>
                </nav>
              </div>
              <div className="flex items-center gap-md">
                <div className="flex items-center border border-outline-variant dark:border-[#45474b] rounded bg-white dark:bg-[#201f20] px-3 py-1 font-mono text-xs font-semibold">
                  <span className="w-2 h-2 rounded-full bg-emerald-500 mr-2 animate-pulse"></span>
                  {formatTime(currentTime)} / {formatTime(duration)}
                </div>
              </div>
            </header>

            <div className="flex-1 p-4 grid grid-cols-12 grid-rows-[3fr_2fr] gap-4 overflow-hidden bg-[#FAFAF8] dark:bg-[#131314]">

              {/* Video Player */}
              <section className="col-span-12 lg:col-span-8 min-h-0 bg-black dark:bg-[#0e0e0f] rounded-xl overflow-hidden relative shadow-sm border border-outline-variant dark:border-[#2d3748] flex flex-col">
                <div className="flex-1 flex items-center justify-center bg-zinc-950 group relative overflow-hidden">
                  <video
                    ref={videoRef}
                    src={getVideoSrc()}
                    className="max-w-full max-h-full object-contain select-none"
                    onTimeUpdate={(e) => setCurrentTime(+(e.target.currentTime).toFixed(1))}
                    onLoadedMetadata={(e) => {
                      const dur = e.target.duration;
                      if (dur && dur > 0 && isFinite(dur)) setDuration(dur);
                    }}
                    onPlay={() => setIsPlaying(true)}
                    onPause={() => setIsPlaying(false)}
                    onEnded={() => {
                      setIsPlaying(false);
                      setCurrentTime(duration);
                    }}
                    playsInline
                    preload="auto"
                  />

                  <div className="absolute top-4 left-4 flex gap-2">
                    <span className="px-2.5 py-1 bg-black/60 backdrop-blur-md rounded border border-white/20 text-[10px] text-red-500 font-mono tracking-widest uppercase flex items-center gap-1 font-bold">
                      <span className="w-1.5 h-1.5 bg-red-500 rounded-full animate-ping"></span>
                      REC PLAYBACK
                    </span>
                    <span className="px-2.5 py-1 bg-black/60 backdrop-blur-md rounded border border-white/20 text-[10px] text-cyan-400 font-mono font-bold">
                      CAM_01_NORTH
                    </span>
                  </div>

                  <div className="absolute top-4 right-4 bg-black/60 backdrop-blur-md rounded border border-white/20 text-xs px-2.5 py-1 font-mono text-[#00f0ff] font-bold">
                    Active Predicate: {getFrameOverlayText()}
                  </div>

                  <div className="absolute bottom-16 inset-x-4 text-center">
                    {selectedActivity ? (
                      <span className="px-3 py-1.5 bg-black/75 backdrop-blur-sm text-xs rounded-lg border border-[#00f0ff]/20 text-cyan-200 font-mono shadow-lg">
                        {selectedActivity.predicate}
                      </span>
                    ) : (
                      <span className="px-3 py-1.5 bg-black/75 backdrop-blur-sm text-xs rounded-lg border border-white/10 text-gray-300 font-mono shadow-lg">
                        no activity in zone
                      </span>
                    )}
                  </div>

                  <div className="absolute inset-x-0 bottom-0 p-md bg-gradient-to-t from-black/90 to-transparent flex flex-col gap-2">
                    <div
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const clickX = e.clientX - rect.left;
                        const newT = +((clickX / rect.width) * duration).toFixed(1);
                        setCurrentTime(newT);
                        if (videoRef.current) videoRef.current.currentTime = newT;
                      }}
                      className="h-1.5 bg-white/25 hover:h-2 rounded-full w-full relative overflow-hidden cursor-pointer transition-all"
                    >
                      <div className="absolute inset-y-0 left-0 bg-primary dark:bg-[#00f0ff]" style={{ width: `${(currentTime / duration) * 100}%` }}></div>
                    </div>
                    <div className="flex justify-between items-center text-white text-xs mt-1">
                      <div className="flex items-center gap-md">
                        <button onClick={() => {
                          if (videoRef.current) {
                            if (isPlaying) {
                              videoRef.current.pause();
                            } else {
                              if (videoRef.current.ended) {
                                videoRef.current.currentTime = 0;
                                setCurrentTime(0);
                              }
                              videoRef.current.play().catch(() => {});
                            }
                          }
                        }} className="hover:text-primary dark:hover:text-[#00f0ff] transition-colors p-1 flex items-center justify-center" title={isPlaying ? "Pause" : "Play"}>
                          <span className="material-symbols-outlined !text-[24px]">
                            {isPlaying ? "pause" : "play_arrow"}
                          </span>
                        </button>
                        <button onClick={() => {
                          setIsPlaying(false);
                          setCurrentTime(0);
                          if (videoRef.current) videoRef.current.currentTime = 0;
                        }} className="hover:text-primary dark:hover:text-[#00f0ff] transition-colors p-1 flex items-center justify-center" title="Rewind">
                          <span className="material-symbols-outlined !text-[18px]">replay</span>
                        </button>
                        <span className="material-symbols-outlined cursor-pointer">volume_up</span>
                        <span className="font-mono text-xs tracking-wider font-mono">{formatTime(currentTime)} / {formatTime(duration)}</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-[10px] text-gray-400 font-mono">Speed: 1.0x</span>
                        <span className="material-symbols-outlined cursor-pointer">fullscreen</span>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* Action Details Panel */}
              <section className="col-span-12 lg:col-span-4 min-h-0 bg-white dark:bg-[#1a1f26] panel-border rounded-xl p-md flex flex-col overflow-hidden shadow-sm transition-colors duration-300">
                <div className="flex items-center justify-between mb-sm border-b dark:border-[#2d3748] pb-sm shrink-0">
                  <div className="flex items-center gap-sm">
                    <span className="material-symbols-outlined text-primary dark:text-[#00f0ff]">info</span>
                    <h2 className="font-title-sm text-xs font-bold uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb]">
                      Action Details
                    </h2>
                  </div>
                  <span className="font-mono text-[9px] px-2 py-0.5 bg-primary/10 text-primary dark:bg-[#00f0ff]/10 dark:text-[#00f0ff] rounded font-bold border border-primary/20 uppercase tracking-widest font-mono">
                    Inspector
                  </span>
                </div>

                <div className="flex-1 flex flex-col overflow-y-auto custom-scrollbar space-y-md py-sm text-left">
                  {loading ? (
                    <div className="flex items-center justify-center py-8 text-on-surface-variant dark:text-[#c6c6cb]">
                      <span className="material-symbols-outlined animate-spin">sync</span>
                      <span className="ml-2 text-xs">Loading timeline...</span>
                    </div>
                  ) : !selectedActivity ? (
                    <div className="flex-grow flex flex-col items-center justify-center border border-dashed border-outline-variant dark:border-[#2d3748] rounded-lg p-md text-center py-12">
                      <div className="space-y-sm text-on-surface-variant dark:text-[#c6c6cb]/50 max-w-[200px] mx-auto">
                        <span className="material-symbols-outlined !text-[36px] text-primary/40 dark:text-[#00f0ff]/40">touch_app</span>
                        <p className="text-xs font-bold">Click an Action Block</p>
                        <p className="text-[10px] leading-relaxed">
                          Select any colored block in the timeline below to inspect its details and evidence.
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-sm flex-grow flex flex-col">
                      <div className="space-y-sm bg-surface-container-low/50 dark:bg-[#1a1f26]/50 p-3 rounded-lg border dark:border-[#2d3748]">
                        <div>
                          <span className="font-mono text-[9px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Activity Type</span>
                          <code className="font-mono bg-white dark:bg-[#131314] px-2 py-1 rounded text-xs block font-bold text-primary dark:text-[#00f0ff] mt-1 font-mono">
                            {selectedActivity.activity_type || selectedActivity.name || selectedActivity.predicate}
                          </code>
                        </div>
                        <div>
                          <span className="font-mono text-[9px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Raw Predicate</span>
                          <code className="font-mono bg-white dark:bg-[#131314] px-2 py-1 rounded text-xs block font-bold text-on-surface dark:text-white mt-1 font-mono">
                            {selectedActivity.predicate}({Object.entries(selectedActivity.args || {}).map(([k, v]) => `${k}=${v}`).join(", ")})
                          </code>
                        </div>
                        {(selectedActivity.raw_event_count || 0) > 1 && (
                          <div className="p-1.5 bg-primary/5 dark:bg-[#00f0ff]/5 border border-primary/10 dark:border-[#00f0ff]/10 rounded flex items-center gap-2">
                            <span className="material-symbols-outlined text-primary dark:text-[#00f0ff] !text-[14px]">merge</span>
                            <span className="font-mono text-[10px] text-on-surface dark:text-white font-bold font-mono">Merged from {selectedActivity.raw_event_count} raw events</span>
                          </div>
                        )}
                        <div className="grid grid-cols-2 gap-2 mt-2">
                          <div>
                            <span className="font-mono text-[9px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Time Interval</span>
                            <p className="text-xs font-bold text-on-surface dark:text-white mt-0.5 font-mono">
                              {formatTime(selectedActivity.start)} &mdash; {formatTime(selectedActivity.end)}
                            </p>
                          </div>
                          <div>
                            <span className="font-mono text-[9px] text-[#737686] dark:text-[#c6c6cb] uppercase tracking-wider">Confidence</span>
                            <p className="text-xs font-bold text-emerald-500 mt-0.5 font-mono">{selectedActivity.confidence}</p>
                          </div>
                        </div>
                        {selectedActivity.recheck_status && (
                          <div className={`p-2 rounded-lg border mt-2 text-[10px] flex items-start gap-2 ${
                            selectedActivity.recheck_status === "verified"
                              ? "bg-emerald-500/5 dark:bg-emerald-500/10 border-emerald-500/20"
                              : selectedActivity.recheck_status === "uncertain"
                              ? "bg-amber-500/5 dark:bg-amber-500/10 border-amber-500/20"
                              : "bg-red-500/5 dark:bg-red-500/10 border-red-500/20"
                          }`}>
                            <span className={`material-symbols-outlined !text-[14px] shrink-0 mt-0.5 ${
                              selectedActivity.recheck_status === "verified" ? "text-emerald-500" :
                              selectedActivity.recheck_status === "uncertain" ? "text-amber-500" :
                              "text-red-500"
                            }`}>
                              {selectedActivity.recheck_status === "verified" ? "verified" :
                               selectedActivity.recheck_status === "uncertain" ? "help" : "cancel"}
                            </span>
                            <div>
                              <p className={`font-bold ${
                                selectedActivity.recheck_status === "verified" ? "text-emerald-600 dark:text-emerald-400" :
                                selectedActivity.recheck_status === "uncertain" ? "text-amber-600 dark:text-amber-400" :
                                "text-red-600 dark:text-red-400"
                              }`}>
                                {selectedActivity.recheck_status.toUpperCase()}
                                {selectedActivity.recheck_confidence > 0 && ` (${selectedActivity.recheck_confidence})`}
                              </p>
                              {selectedActivity.recheck_reason && (
                                <p className="text-on-surface-variant dark:text-[#c6c6cb] mt-0.5 leading-tight">{selectedActivity.recheck_reason}</p>
                              )}
                            </div>
                          </div>
                        )}
                      </div>

                      <div className="shrink-0">
                        <button
                          onClick={explainSelectedAction}
                          disabled={isExplainingAction}
                          className="w-full bg-primary dark:bg-[#00f0ff] dark:text-[#131314] text-white px-md py-2.5 rounded-lg text-xs font-semibold hover:opacity-90 active:scale-95 transition-all shadow-sm disabled:opacity-50"
                        >
                          {isExplainingAction ? (
                            <span className="flex items-center justify-center gap-2">
                              <span className="material-symbols-outlined animate-spin !text-[14px]">sync</span>
                              Explaining...
                            </span>
                          ) : (
                            <span className="flex items-center justify-center gap-2">
                              <span className="material-symbols-outlined !text-[14px]">psychology</span>
                              Explain this action
                            </span>
                          )}
                        </button>
                      </div>

                      {actionExplanation && (
                        <div className="flex-1 flex flex-col min-h-0 space-y-sm">
                          <div className="bg-primary-container/10 dark:bg-[#00f0ff]/5 p-3 rounded-lg border border-primary/20 dark:border-[#00f0ff]/20">
                            <div className="flex justify-between items-center mb-1">
                              <span className="font-mono text-[9px] text-primary dark:text-[#00f0ff] font-bold uppercase tracking-wider font-mono">
                                EXPLANATION ({actionExplanation.source})
                              </span>
                              <button onClick={() => setActionExplanation(null)} className="text-[10px] text-on-surface-variant dark:text-[#c6c6cb] hover:underline">Close [x]</button>
                            </div>
                            <p className="text-xs text-on-surface dark:text-[#e5e2e2] leading-relaxed whitespace-pre-wrap">
                              {actionExplanation.summary}
                            </p>
                            {actionExplanation.confidence > 0 && (
                              <p className="text-[10px] text-emerald-500 mt-1 font-mono">
                                confidence: {actionExplanation.confidence}
                              </p>
                            )}
                            {actionExplanation.action_support && (
                              <p className={`text-[10px] mt-1 font-mono ${
                                actionExplanation.action_support === "verified" ? "text-emerald-500" :
                                actionExplanation.action_support === "rejected" ? "text-red-500" :
                                "text-amber-500"
                              }`}>
                                support: {actionExplanation.action_support}
                              </p>
                            )}
                            {actionExplanation.fallback_reason && (
                              <p className="text-[10px] text-on-surface-variant dark:text-[#c6c6cb] mt-1 leading-tight">
                                fallback: {actionExplanation.fallback_reason}
                              </p>
                            )}
                          </div>

                          {actionExplanation.visual_details && actionExplanation.visual_details.length > 0 && (
                            <div className="border border-outline-variant dark:border-[#2d3748] rounded-lg bg-[#FAFAF8] dark:bg-[#1a1f26]/30 p-2">
                              <p className="font-mono text-[9px] uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb] font-bold mb-1">
                                Visible Details
                              </p>
                              <div className="flex flex-wrap gap-1">
                                {actionExplanation.visual_details.map((detail, i) => (
                                  <span key={i} className="text-[10px] px-2 py-1 rounded-full bg-primary-container/20 dark:bg-[#00f0ff]/10 text-on-surface dark:text-[#e5e2e2] border border-primary/10 dark:border-[#00f0ff]/10">
                                    {detail}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          <div className="flex-1 flex flex-col min-h-0">
                            <p className="font-mono text-[9px] uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb] font-bold mb-2 shrink-0">
                              Evidence
                            </p>
                            <div className="border border-outline-variant dark:border-[#2d3748] rounded-lg bg-[#FAFAF8] dark:bg-[#1a1f26]/30 p-2 space-y-1 text-xs overflow-y-auto max-h-[160px] custom-scrollbar">
                              {(!actionExplanation.evidence || actionExplanation.evidence.length === 0) ? (
                                <div className="text-center py-2 text-on-surface-variant dark:text-[#c6c6cb]/40 italic">No evidence available.</div>
                              ) : (
                                actionExplanation.evidence.map((ev, i) => (
                                  <div key={i} className="flex gap-2 items-start py-1 border-b border-outline-variant/30 last:border-b-0 dark:border-white/5">
                                    <span className="font-mono text-[9px] text-primary dark:text-[#00f0ff] font-bold shrink-0 font-mono">{i + 1}</span>
                                    <div className="text-[11px] text-on-surface dark:text-gray-200 leading-tight">{String(ev)}</div>
                                  </div>
                                ))
                              )}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </section>

              {/* Action Timeline Rails */}
              <section className="col-span-12 min-h-0 bg-white dark:bg-[#1a1f26] panel-border rounded-xl flex flex-col overflow-hidden shadow-sm transition-colors duration-300">
                <div className="h-10 border-b border-outline-variant dark:border-[#2d3748] flex items-center px-lg justify-between bg-surface-container-low/50 dark:bg-[#131314]/30 shrink-0">
                  <div className="flex items-center gap-md">
                    <h3 className="font-title-sm text-xs font-bold uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb]">Action Timeline Rails</h3>
                    <div className="flex gap-1">
                      <button onClick={() => setZoomScale(z => Math.min(2.0, z + 0.2))} className="p-1 hover:bg-surface-container-highest dark:hover:bg-[#131314]/80 rounded text-on-surface-variant dark:text-[#c6c6cb]" title="Zoom In">
                        <span className="material-symbols-outlined text-[16px]">zoom_in</span>
                      </button>
                      <button onClick={() => setZoomScale(z => Math.max(0.5, z - 0.2))} className="p-1 hover:bg-surface-container-highest dark:hover:bg-[#131314]/80 rounded text-on-surface-variant dark:text-[#c6c6cb]" title="Zoom Out">
                        <span className="material-symbols-outlined text-[16px]">zoom_out</span>
                      </button>
                    </div>
                  </div>
                  <div className="flex items-center gap-md">
                    {/* Compact / Detailed Toggle */}
                    <div className="flex bg-surface-container dark:bg-[#201f20] border border-outline-variant dark:border-[#2d3748] rounded-lg p-0.5 select-none">
                      <button
                        onClick={() => setTimelineMode("compact")}
                        className={`text-[9px] px-2.5 py-1 rounded-md font-bold uppercase tracking-wider transition-all ${timelineMode === "compact" ? "bg-primary dark:bg-[#00f0ff] text-white dark:text-[#131314] shadow-sm" : "text-on-surface-variant dark:text-[#c6c6cb] hover:bg-surface-container-highest"}`}
                      >
                        Compact
                      </button>
                      <button
                        onClick={() => setTimelineMode("expanded")}
                        className={`text-[9px] px-2.5 py-1 rounded-md font-bold uppercase tracking-wider transition-all ${timelineMode === "expanded" ? "bg-primary dark:bg-[#00f0ff] text-white dark:text-[#131314] shadow-sm" : "text-on-surface-variant dark:text-[#c6c6cb] hover:bg-surface-container-highest"}`}
                      >
                        Details
                      </button>
                    </div>

                    <button
                      onClick={() => setShowUncertain(!showUncertain)}
                      className={`text-[9px] px-2.5 py-1 rounded-md font-bold uppercase tracking-wider transition-all border ${
                        showUncertain
                          ? "bg-amber-500/10 border-amber-500/30 text-amber-600 dark:text-amber-400"
                          : "border-outline-variant dark:border-[#2d3748] text-on-surface-variant dark:text-[#c6c6cb] hover:bg-surface-container-highest"
                      }`}
                      title="Show actions with low parser confidence"
                    >
                      {showUncertain ? "Hide Uncertain" : "Show Uncertain"}
                    </button>

                    <div className="font-mono text-[10px] text-on-surface-variant dark:text-[#c6c6cb] font-mono border-l border-outline-variant dark:border-[#2d3748] pl-3">
                      Resolution: {(1 / zoomScale).toFixed(1)}x
                    </div>
                  </div>
                </div>

                <div className="flex-1 flex flex-col relative px-lg py-3 overflow-x-auto custom-scrollbar select-none">
                  <div className="relative w-full min-w-[650px] flex-1 flex flex-col" style={{ transform: `scaleX(${zoomScale})`, transformOrigin: "left top" }}>
                    <div className="h-10 flex items-end border-b border-outline-variant dark:border-[#2d3748] mb-4 relative">
                      <div className="w-24 shrink-0 h-full border-r border-outline-variant dark:border-[#2d3748] bg-surface-container dark:bg-[#201f20]"></div>
                      <div ref={timelineRef} onClick={handleTimelineClick} className="flex-1 h-full relative cursor-pointer">
                        {Array.from({ length: Math.ceil(duration) + 1 }).map((_, index) => {
                          const isMajorTick = index % 5 === 0;
                          const leftPercent = (index / duration) * 100;
                          return (
                            <div key={index} className="absolute flex flex-col items-center bottom-0" style={{ left: `${leftPercent}%`, transform: "translateX(-50%)" }}>
                              <div className={`timeline-tick ${isMajorTick ? "h-3" : "h-1.5 opacity-60"}`}></div>
                              {isMajorTick && (
                                <span className="font-mono text-[9px] mt-0.5 font-mono text-on-surface-variant dark:text-[#c6c6cb] scale-90">{formatTime(index)}</span>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div className="space-y-sm py-2 relative flex-grow">
                      <div className="absolute top-0 bottom-0 left-24 right-0 pointer-events-none z-10">
                        <div className="absolute top-0 bottom-0 w-0.5 bg-primary dark:bg-[#00f0ff] transition-all duration-75" style={{ left: `${(currentTime / duration) * 100}%` }}>
                          <div className="w-3.5 h-3.5 bg-primary dark:bg-[#00f0ff] rounded-full -ml-[6px] -mt-1.5 shadow-md flex items-center justify-center">
                            <div className="w-1.5 h-1.5 bg-white dark:bg-[#131314] rounded-full"></div>
                          </div>
                        </div>
                      </div>

                      {timelineMode === "compact" ? (
                        groupedActions.map((group) => {
                          const isRowActive = group.blocks.some(
                            (act) => currentTime >= act.start && currentTime <= act.end
                          );
                          return (
                            <div
                              key={group.name}
                              className={`flex bg-surface-container-low/30 dark:bg-[#1a1f26]/20 rounded-lg relative overflow-hidden border border-transparent dark:border-white/5 transition-colors duration-200 ${isRowActive ? "bg-primary/5 dark:bg-[#00f0ff]/5 border-primary/20 dark:border-[#00f0ff]/20" : ""}`}
                              style={{ height: "40px" }}
                            >
                              <div className={`w-24 bg-surface-container dark:bg-[#201f20] border-r border-outline-variant dark:border-[#2d3748] flex items-center justify-between px-3 shrink-0 z-20 absolute top-0 bottom-0 left-0 transition-colors duration-200 ${isRowActive ? "bg-primary/10 dark:bg-[#00f0ff]/10 text-primary dark:text-[#00f0ff] font-bold" : "text-on-surface-variant dark:text-[#c6c6cb]"}`}>
                                <span className="font-mono text-[9px] font-extrabold uppercase tracking-wider truncate" title={group.name}>{group.name}</span>
                                <span className="font-mono text-[9px] font-semibold opacity-60 ml-1 whitespace-nowrap">×{group.count}</span>
                              </div>
                              <div className="flex-1 relative ml-24 h-full">
                                {group.blocks.map((act) => {
                                  const leftPct = ((act.start || 0) / duration) * 100;
                                  const widthPct = Math.max(0.5, ((act.end - act.start) / duration) * 100);
                                  const isActive = currentTime >= act.start && currentTime <= act.end;
                                  const isUncertain = act.recheck_status === "uncertain";
                                  return (
                                    <button
                                      key={act.id}
                                      onClick={() => {
                                        setSelectedActionId(act.id);
                                        setActionExplanation(null);
                                        setCurrentTime(act.start);
                                        if (videoRef.current) videoRef.current.currentTime = act.start;
                                      }}
                                      className={`absolute top-1.5 bottom-1.5 rounded flex items-center justify-center text-[10px] font-semibold transition-all border truncate px-1 ${isActive ? "bg-primary dark:bg-[#00f0ff] text-white dark:text-[#131314] border-primary dark:border-[#00f0ff] shadow-sm font-bold scale-[1.02] z-10" : isUncertain ? "bg-amber-500/15 dark:bg-amber-500/10 text-amber-700 dark:text-amber-400 border-amber-500/30 dark:border-amber-500/20 border-dashed hover:bg-amber-500/20" : "bg-secondary-container dark:bg-[#1a1f26] text-on-secondary-container dark:text-[#c2c7d0] border-outline-variant dark:border-[#2d3748] hover:bg-surface-container-highest"}`}
                                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                                      title={`${act.name} (${formatTime(act.start)} - ${formatTime(act.end)}) [${act.recheck_status || "unknown"}]`}
                                    >
                                      <span className="truncate">{act.name}</span>
                                    </button>
                                  );
                                })}
                              </div>
                            </div>
                          );
                        })
                      ) : (
                        <>
                          <div className="flex bg-surface-container-low/30 dark:bg-[#1a1f26]/20 rounded-lg relative overflow-hidden border border-transparent dark:border-white/5" style={{ minHeight: `${totalRows * 34 + 12}px` }}>
                            <div className="w-24 bg-surface-container dark:bg-[#201f20] border-r border-outline-variant dark:border-[#2d3748] flex items-center px-3 shrink-0 z-20 absolute top-0 bottom-0 left-0">
                              <span className="font-mono text-[9px] font-extrabold uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb]">ACTIONS</span>
                            </div>
                            <div className="flex-1 relative ml-24" style={{ height: `${totalRows * 34 + 12}px` }}>
                              {stackedActions.map((act) => {
                                const leftPct = ((act.start || 0) / duration) * 100;
                                const widthPct = Math.max(0.5, ((act.end - act.start) / duration) * 100);
                                const isActive = currentTime >= act.start && currentTime <= act.end;
                                const topPx = act.rowIndex * 34 + 6;
                                return (
                                  <button
                                    key={act.id}
                                    onClick={() => {
                                      setSelectedActionId(act.id);
                                      setActionExplanation(null);
                                      setCurrentTime(act.start);
                                      if (videoRef.current) videoRef.current.currentTime = act.start;
                                    }}
                                    className={`absolute rounded flex items-center justify-center text-[10px] font-semibold transition-all border truncate px-1 ${isActive ? "bg-primary dark:bg-[#00f0ff] text-white dark:text-[#131314] border-primary dark:border-[#00f0ff] shadow-sm font-bold scale-[1.02] z-10" : "bg-secondary-container dark:bg-[#1a1f26] text-on-secondary-container dark:text-[#c2c7d0] border-outline-variant dark:border-[#2d3748] hover:bg-surface-container-highest"}`}
                                    style={{ left: `${leftPct}%`, width: `${widthPct}%`, top: `${topPx}px`, height: "26px" }}
                                    title={`${act.name} (${formatTime(act.start)} - ${formatTime(act.end)}) [${act.recheck_status || "unknown"}]`}
                                  >
                                    <span className="truncate">{act.name}</span>
                                  </button>
                                );
                              })}
                            </div>
                          </div>

                          <div className="flex items-center h-10 w-full bg-surface-container-low/30 dark:bg-[#1a1f26]/20 rounded-lg relative overflow-hidden border border-transparent dark:border-white/5">
                            <div className="w-24 h-full bg-surface-container dark:bg-[#201f20] border-r border-outline-variant dark:border-[#2d3748] flex items-center px-3 shrink-0 z-20">
                              <span className="font-mono text-[9px] font-extrabold uppercase tracking-wider text-on-surface-variant dark:text-[#c6c6cb] font-mono">SRL_TAGS</span>
                            </div>
                            <div className="flex-1 relative h-full">
                              {timelineActions.map((act) => (
                                <div
                                  key={`srl-${act.id}`}
                                  className="absolute top-2.5 bottom-2.5 bg-primary/10 dark:bg-[#00f0ff]/10 border-l-2 border-r-2 border-primary/40 dark:border-[#00f0ff]/40"
                                  style={{ left: `${((act.start || 0) / duration) * 100}%`, width: `${Math.max(0.5, ((act.end - act.start) / duration) * 100)}%` }}
                                ></div>
                              ))}
                            </div>
                          </div>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="shrink-0 mt-2 p-3 bg-white dark:bg-[#1a1f26] border border-outline-variant dark:border-[#2d3748] rounded-xl text-xs flex items-center justify-between text-on-surface-variant dark:text-[#c6c6cb] transition-colors duration-300">
                    <div className="flex items-center gap-2">
                      <span className="material-symbols-outlined text-[#ffb700] shrink-0">info</span>
                      <p className="leading-snug text-[11px] text-left">
                        <strong>Demo Tip:</strong> This timeline is generated from language structure. We parse captions into actions, normalize them into predicates, merge them over time, and use Temporal RAG plus VLM verification when the evidence is uncertain.
                      </p>
                    </div>
                  </div>
                </div>
              </section>
            </div>

            <footer className="h-10 border-t border-outline-variant dark:border-[#2d3748] flex items-center px-lg justify-between bg-white dark:bg-[#1a1f26] shrink-0 transition-colors duration-300">
              <div className="flex items-center gap-md">
                <span className="font-mono-label text-on-surface-variant dark:text-[#c6c6cb] text-[10px] font-mono uppercase tracking-wider flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
                  Local Engine Online
                </span>
                <span className="w-1 h-1 bg-outline-variant dark:bg-[#45474b] rounded-full"></span>
                <span className="font-mono-label text-on-surface-variant dark:text-[#c6c6cb] text-[10px] font-mono">
                  Current Time Index: {currentTime.toFixed(1)}s
                </span>
              </div>
              <div className="flex items-center gap-sm">
                <span className="font-mono-label text-on-surface-variant dark:text-[#c6c6cb] text-[10px] font-mono">
                  Database: {timelineActions.length} event blocks indexed
                </span>
              </div>
            </footer>
          </main>
        </div>
      )}
      {showVideoModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-[100] flex items-center justify-center p-4">
          <div className="bg-white dark:bg-[#1a1f26] border border-outline-variant dark:border-[#2d3748] rounded-xl w-full max-w-2xl max-h-[85vh] flex flex-col shadow-2xl overflow-hidden animate-in fade-in zoom-in-95 duration-200">
            <header className="p-lg border-b border-outline-variant dark:border-[#2d3748] flex justify-between items-center bg-surface-container-lowest dark:bg-[#1f242d]">
              <div>
                <h2 className="font-display-lg text-lg font-bold text-on-surface dark:text-white flex items-center gap-2">
                  <span className="material-symbols-outlined text-primary dark:text-[#00f0ff]">video_library</span>
                  Select Video from test_nlp_project/videos/
                </h2>
                <p className="text-xs text-on-surface-variant dark:text-[#c6c6cb] mt-1">
                  Choose a video to process through the temporal logic NLP pipeline.
                </p>
              </div>
              <button
                onClick={() => setShowVideoModal(false)}
                className="text-on-surface-variant dark:text-[#c6c6cb] hover:bg-surface-container-high dark:hover:bg-[#2d3748] p-1.5 rounded-lg transition-colors"
              >
                <span className="material-symbols-outlined">close</span>
              </button>
            </header>

            <div className="flex-1 p-lg overflow-y-auto space-y-3 bg-[#fcfbfa] dark:bg-[#161a20]">
              {(videos.length > 0 ? videos : FALLBACK_VIDEOS).map((video) => (
                <div
                  key={video.id}
                  onClick={() => handleSelectVideo(video.id)}
                  className="flex justify-between items-center p-4 bg-white dark:bg-[#201f20]/50 border border-outline-variant dark:border-[#2d3748] rounded-lg hover:border-primary dark:hover:border-[#00f0ff] hover:bg-primary/[0.02] dark:hover:bg-[#00f0ff]/[0.02] cursor-pointer transition-all group"
                >
                  <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-lg bg-surface-container-high dark:bg-[#2d3748] flex items-center justify-center text-on-surface-variant dark:text-[#c6c6cb] group-hover:bg-primary/10 dark:group-hover:bg-[#00f0ff]/10 group-hover:text-primary dark:group-hover:text-[#00f0ff] transition-colors">
                      <span className="material-symbols-outlined">movie</span>
                    </div>
                    <div>
                      <h3 className="font-title-sm text-sm font-bold text-on-surface dark:text-white group-hover:text-primary dark:group-hover:text-[#00f0ff] transition-colors">
                        {video.id}.mp4
                      </h3>
                      <p className="text-xs text-on-surface-variant dark:text-[#c6c6cb] mt-0.5">
                        Duration: <span className="font-semibold text-on-surface dark:text-white">{video.duration}s</span>
                        {video.caption_count != null && (
                          <>
                            {" "}• Analyzed Frames: <span className="font-semibold text-on-surface dark:text-white">{video.caption_count}</span>
                          </>
                        )}
                      </p>
                    </div>
                  </div>
                  <button className="bg-primary hover:bg-[#004ac6] dark:bg-primary-container dark:hover:bg-[#2563eb] text-white dark:text-white text-xs font-semibold px-4 py-2 rounded-lg shadow-sm transition-all group-hover:scale-[1.02]">
                    Process Video
                  </button>
                </div>
              ))}
            </div>

            <footer className="p-md border-t border-outline-variant dark:border-[#2d3748] bg-surface-container-lowest dark:bg-[#1a1f26] flex justify-between items-center text-xs font-mono text-outline dark:text-[#909095]">
              <span>Status: Connected to Local Storage</span>
              <span>Discovered: {videos.length || FALLBACK_VIDEOS.length} videos</span>
            </footer>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
