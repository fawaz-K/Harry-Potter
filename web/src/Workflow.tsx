import { useState, useEffect, useRef, useMemo } from "react";
import {
  BaseEdge,
  getSmoothStepPath,
  type EdgeProps,
  type Edge,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type BuiltInEdge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import {
  ArrowDownWideNarrow,
  BookOpenCheck,
  BrainCircuit,
  CheckCheck,
  ClipboardCheck,
  FileStack,
  GitFork,
  GitMerge,
  Layers,
  Maximize,
  MessageCircleQuestion,
  Minimize,
  Minus,
  Network,
  PanelRightClose,
  Plus,
  RefreshCw,
  RotateCcw,
  Scan,
  ScanText,
  Search,
  Waypoints,
  X,
  type LucideIcon,
} from "lucide-react";
import {
  providers,
  seconds,
  type Status,
  type Turn,
  type TraceEvent,
} from "./chat";
import { Archivist, poseFor, poseOf } from "./Archivist";
import { Grounds } from "./Grounds";

const stages: Record<string, [string, LucideIcon, string]> = {
  question: [
    "User question",
    MessageCircleQuestion,
    "Receive the question and open the published index.",
  ],
  analyze: [
    "Query processing",
    ScanText,
    "Resolve follow-ups, analyze scope and decompose the question.",
  ],
  route: [
    "Query router",
    GitFork,
    "Choose retrieval, clarification or a direct response.",
  ],
  encode: [
    "Query encoding",
    Layers,
    "BGE-M3 encodes each query for the selected searches.",
  ],
  hybrid: [
    "Hybrid retrieval",
    Search,
    "Full search fuses all three rankings. With a shortlist, dense and sparse rankings are fused first and ColBERT orders the candidates.",
  ],
  raptor: [
    "RAPTOR",
    Network,
    "Find relevant levels of the summary tree and recover the original children.",
  ],
  graph: [
    "GraphRAG",
    Waypoints,
    "Look up entities, supported relationships and communities.",
  ],
  aggregate: [
    "Evidence aggregation",
    GitMerge,
    "Merge ranked original children by ID across searches and rounds.",
  ],
  rerank: [
    "Cross-encoder reranking",
    ArrowDownWideNarrow,
    "Score question and passage pairs with the cross-encoder.",
  ],
  optimize: [
    "Context augmentation",
    FileStack,
    "Restore nearby text, merge overlaps and fit the prompt budget. Local token counts are estimates.",
  ],
  assess: [
    "Evidence assessment",
    ClipboardCheck,
    "Check whether the passages cover the question before drafting.",
  ],
  generate: [
    "LLM generation",
    BrainCircuit,
    "Draft an answer using the selected evidence. Streamed drafts may change during verification.",
  ],
  verify: [
    "Citation verification",
    CheckCheck,
    "Validate source IDs and check claims against cited evidence.",
  ],
  correct: [
    "Correction",
    RefreshCw,
    "Retry retrieval within the remaining search and correction budget.",
  ],
  finish: [
    "Answer + citations",
    BookOpenCheck,
    "Return the verified answer and citations, clarification or abstention.",
  ],
};
const colors = {
  pending: "var(--thread)",
  running: "#4f74e0",
  completed: "#2f9a62",
  skipped: "var(--thread)",
  failed: "#cf3d52",
};
const statusNames = {
  completed: "Completed",
  running: "Running",
  pending: "Pending",
  skipped: "Skipped",
  failed: "Failed",
};
type Block = Node<
  {
    status: Status;
    model: string;
    searches: number;
    pool: number;
    open: (id: string) => void;
  },
  "block"
>;
// A folded paper bird carries the question to the step that is working.
function Bird() {
  return (
    <>
      <path d="M15 0L-13 -12L-6 0L-13 12Z" fill="#fff6da" />
      <path d="M15 0H-6" fill="none" />
    </>
  );
}
function Flight({ path }: { path: string }) {
  return (
    <g className="messenger">
      <Bird />
      <animateMotion
        dur="1.5s"
        repeatCount="indefinite"
        rotate="auto"
        path={path}
      />
    </g>
  );
}
function BlockNode({ id, data }: { id: string; data: Block["data"] }) {
  const [title, Icon] = stages[id];
  const sub =
    id === "raptor" ? "Summary tree" : id === "graph" ? "Entities & links" : "";
  return (
    <div className={"block " + data.status + " " + id}>
      {id === "question" && data.status === "pending" && (
        <svg className="waiting" viewBox="-16 -20 34 32" aria-hidden="true">
          <Bird />
        </svg>
      )}
      {data.status === "running" && (
        <Archivist pose={poseFor(id)} className="perch" />
      )}
      <Handle position={Position.Top} type="target" />
      <Handle position={Position.Left} id="l" type="target" />
      <Handle position={Position.Right} id="r" type="target" />
      <button
        className="nodeTitle"
        title={title + " · " + statusNames[data.status]}
        onClick={() => data.open(id)}
      >
        {!sub && <Icon size={20} />}
        <span>
          {title}
          {id === "hybrid" &&
            data.status === "running" &&
            data.searches > 1 &&
            " × " + data.searches}
        </span>
      </button>
      {sub && (
        <button className="branchBody" onClick={() => data.open(id)}>
          <span>{sub}</span>
          <Icon size={42} strokeWidth={1.55} />
        </button>
      )}
      {id === "generate" && <small>{data.model}</small>}
      {id === "hybrid" && (
        <div className="hybridInside">
          <div>
            {(data.pool
              ? ["Dense", "Sparse"]
              : ["Dense", "Sparse", "ColBERT"]
            ).map((k) => (
              <button key={k} onClick={() => data.open(k)}>
                {k}
              </button>
            ))}
          </div>
          <svg
            viewBox="0 0 240 32"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <path
              d={
                data.pool
                  ? "M60 0V15H180V0M120 15V29M115 23L120 29L125 23"
                  : "M39 0V10Q39 15 44 15H196Q201 15 201 10V0M120 0V29M115 23L120 29L125 23"
              }
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            />
          </svg>
          <button onClick={() => data.open("RRF fusion")}>
            {data.pool ? "RRF top " + data.pool + " → ColBERT" : "RRF fusion"}
          </button>
        </div>
      )}
      <Handle position={Position.Bottom} type="source" />
      <Handle position={Position.Left} type="source" id="left" />
      <Handle position={Position.Right} type="source" id="right" />
    </div>
  );
}
const nodeTypes = {
  block: (props: NodeProps<Block>) => <BlockNode {...props} />,
};
const shape: [string, number, number, number, number][] = [
  ["question", 0, 0, 236, 42],
  ["analyze", 0, 61, 244, 42],
  ["route", 0, 122, 224, 42],
  ["encode", 0, 183, 230, 42],
  ["hybrid", -201, 262, 268, 148],
  ["raptor", 36, 262, 166, 148],
  ["graph", 237, 262, 196, 148],
  ["aggregate", 0, 448, 280, 42],
  ["rerank", 0, 509, 296, 42],
  ["optimize", 0, 570, 284, 42],
  ["assess", 0, 631, 276, 42],
  ["generate", 0, 692, 320, 63],
  ["verify", 0, 774, 268, 42],
  ["finish", 0, 835, 240, 42],
];
// Keep conditional returns outside the search branches.
function ReturnEdge({
  source,
  target,
  sourceX,
  sourceY,
  targetX,
  targetY,
  style,
  markerEnd,
  data,
}: EdgeProps) {
  const lane =
    source === "route"
      ? -350
      : source === "correct" && target === "encode"
        ? 350
        : target === "correct" || source === "correct"
          ? 165
          : -191;
  const path = `M ${sourceX} ${sourceY} H ${lane} V ${targetY} H ${targetX}`;
  return (
    <>
      <BaseEdge path={path} style={style} markerEnd={markerEnd} />
      {data?.flying === true && <Flight path={path} />}
    </>
  );
}
function FlightEdge(props: EdgeProps) {
  const [path] = getSmoothStepPath({ ...props, borderRadius: 11, offset: 5 });
  const { sourceX: x, sourceY, targetX, targetY, data } = props;
  // Stacked steps sit too close to fly between, so the bird loops out past their right edge.
  const side = x + Number(data?.reach);
  const route =
    Math.abs(x - targetX) < 5
      ? `M ${side} ${sourceY - 21} C ${side + 80} ${sourceY - 21} ${side + 80} ${targetY + 21} ${side} ${targetY + 21}`
      : path;
  return (
    <>
      <BaseEdge path={path} style={props.style} markerEnd={props.markerEnd} />
      <Flight path={route} />
    </>
  );
}
const edgeTypes = { feedback: ReturnEdge, flight: FlightEdge };
const links = [
  ["question", "analyze"],
  ["analyze", "route"],
  ["route", "encode"],
  ...["hybrid", "raptor", "graph"].flatMap((k) => [
    ["encode", k],
    [k, "aggregate"],
  ]),
  ["aggregate", "rerank"],
  ["rerank", "optimize"],
  ["optimize", "assess"],
  ["assess", "generate"],
  ["generate", "verify"],
  ["verify", "finish"],
];
const extra = [
  ["route", "finish", "left", "l"],
  ["assess", "finish", "left", "l"],
  ["verify", "generate", "left", "l"],
  ["assess", "correct", "right", "l"],
  ["verify", "correct", "right", "l"],
  ["correct", "encode", "right", "r"],
  ["correct", "finish", "left", "r"],
];

// A retry runs these again, so their first-round results no longer describe the turn.
const redone = [
  "encode",
  "hybrid",
  "raptor",
  "graph",
  "aggregate",
  "rerank",
  "optimize",
  "assess",
  "generate",
  "verify",
];

function diagram(
  events: TraceEvent[],
  model: string,
  open: (id: string) => void,
) {
  const states: Record<string, Status> = {};
  const transitions = new Set<string>();
  const activeSearches = new Set<unknown>();
  let pool = 0;
  for (const e of events) {
    if (e.stage === "hybrid" && typeof e.metadata.colbert_pool === "number")
      pool = e.metadata.colbert_pool;
    if (e.event === "query_started") activeSearches.add(e.metadata.query);
    if (e.event === "query_results") activeSearches.delete(e.metadata.query);
    // A cached retry does not undo work that already ran.
    if (e.status !== "skipped" || !states[e.stage]) states[e.stage] = e.status;
    if (e.metadata.next)
      transitions.add(
        e.stage + (e.metadata.next === "retrieve" ? "encode" : e.metadata.next),
      );
    if (e.stage === "correct" && e.metadata.next === "retrieve")
      for (const id of redone) delete states[id];
  }
  const nodes: Block[] = [];
  function add(
    id: string,
    x: number,
    y: number,
    width: number,
    height: number,
  ) {
    nodes.push({
      id,
      type: "block",
      position: { x: x - width / 2, y },
      width,
      height,
      data: {
        status: states[id] || "pending",
        model,
        searches: activeSearches.size,
        pool,
        open,
      },
    });
  }
  shape.forEach((n) => add(...n));
  if (states.correct && states.correct !== "skipped")
    add("correct", 247, 664, 156, 46);
  const edges: (
    BuiltInEdge | Edge<Record<string, unknown>, "feedback" | "flight">
  )[] = [];
  for (const [source, target, sourceHandle, targetHandle] of [
    ...links,
    ...extra,
  ]) {
    const id = source + target;
    if (sourceHandle && !transitions.has(id)) continue;
    const a = states[source],
      b = states[target];
    let status: Status = "pending";
    // The loop stays lit while the redone stages wait.
    if (source === "correct" || target === "correct")
      status = states.correct || "pending";
    else if (a === "skipped" || b === "skipped") status = "skipped";
    else if (a === "failed" || b === "failed") status = "failed";
    else if (a === "completed" && b) status = b;
    if (
      source === "verify" &&
      target === "finish" &&
      b === "completed" &&
      !transitions.has(id)
    )
      status = "skipped";
    if (
      source === "assess" &&
      target === "generate" &&
      a === "completed" &&
      !transitions.has(id)
    )
      status = "skipped";
    const color = colors[status];
    const path = sourceHandle
      ? { type: "feedback" as const, data: { flying: status === "running" } }
      : status === "running"
        ? {
            type: "flight" as const,
            data: { reach: (shape.find((n) => n[0] === target)?.[3] || 0) / 2 },
          }
        : {
            type: "smoothstep" as const,
            pathOptions: { borderRadius: 11, offset: 5 },
          };
    edges.push({
      id,
      source,
      target,
      sourceHandle,
      targetHandle,
      ...path,
      zIndex:
        status === "running" || status === "failed"
          ? 3
          : status === "completed"
            ? 2
            : 0,
      animated: status === "running",
      className: status,
      style: {
        stroke: color,
        strokeWidth: status === "running" ? 3 : 2.1,
        strokeDasharray: status === "skipped" ? "6 5" : undefined,
      },
      markerEnd: { type: MarkerType.ArrowClosed, color, width: 9, height: 9 },
    });
  }
  return { nodes, edges };
}

function Data({ value }: { value: unknown }) {
  if (Array.isArray(value))
    return !value.length ? (
      <>None</>
    ) : value.every((x) => typeof x !== "object") ? (
      <>{value.join(", ")}</>
    ) : (
      <details>
        <summary>
          {value.length} {value.length === 1 ? "record" : "records"}
        </summary>
        {value.map((item, i) => (
          <div className="record" key={i}>
            <Data value={item} />
          </div>
        ))}
      </details>
    );
  if (value && typeof value === "object")
    return (
      <dl>
        {Object.entries(value).map(([key, v]) => (
          <div key={key}>
            <dt>{key.replaceAll("_", " ")}</dt>
            <dd>
              <Data value={v} />
            </dd>
          </div>
        ))}
      </dl>
    );
  return (
    <>
      {typeof value === "number" && !Number.isInteger(value)
        ? Number(value.toFixed(5))
        : String(value ?? "Unavailable")}
    </>
  );
}
const nativeDetails: Record<string, string> = {
  Dense: "Compare sentence meaning with dense BGE-M3 vectors.",
  Sparse: "Match weighted terms in the question and passage.",
  ColBERT: "Compare multiple token vectors with exact late interaction.",
  "RRF fusion":
    "Combine the input rankings by reciprocal rank. Qdrant does not report pre-fusion counts.",
};
function Details({
  selected,
  events,
  close,
  model,
}: {
  selected: string;
  events: TraceEvent[];
  close: () => void;
  model: string;
}) {
  const key = selected in stages ? selected : "hybrid";
  const rows = events.filter(
    (e) => e.stage === key || (key === "route" && e.stage === "retrieve"),
  );
  return (
    <aside className="inspector" aria-label="Execution details">
      <div className="bar">
        <h3>{stages[selected]?.[0] || selected}</h3>
        <button title="Close details" onClick={close}>
          <X />
        </button>
      </div>
      <p>
        {nativeDetails[selected]} {stages[key][2]}
      </p>
      {key === "generate" && <b>{model}</b>}
      {rows.length === 0 && <p>No execution data yet.</p>}
      {rows.map((e, i) => (
        <section key={i}>
          <div className={"event " + e.status}>
            <b>{e.event.replaceAll("_", " ")}</b>
            {e.duration > 0 && seconds(e.duration)}
          </div>
          <small>{new Date(e.timestamp).toLocaleTimeString()}</small>
          <Data value={e.metadata} />
        </section>
      ))}
    </aside>
  );
}

const empty: TraceEvent[] = [];
function Canvas({
  turn,
  profile,
  full,
}: {
  turn?: Turn;
  profile: string;
  full: boolean;
}) {
  const [selected, select] = useState("");
  const events = turn?.events || empty;
  const model = turn ? (providers[turn.provider] ?? turn.provider) + " · " + turn.model : profile;
  const { nodes, edges } = useMemo(
    () => diagram(events, model, select),
    [events, model],
  );
  const flow = useReactFlow<Block>();
  const box = useRef<HTMLDivElement>(null);
  const fit = () => flow.fitView({ padding: 0.045, maxZoom: 1.35 });
  useEffect(() => {
    const observer = new ResizeObserver(() => {
      fit();
    });
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, [flow, full]);
  useEffect(() => {
    select("");
  }, [turn?.id]);
  return (
    <div className="canvas" ref={box}>
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        minZoom={0.25}
        maxZoom={2.6}
        onNodeClick={(e, node) => {
          if (!(e.target as Element).closest("button")) select(node.id);
        }}
        onPaneClick={() => select("")}
        fitView
        fitViewOptions={{ padding: 0.045, maxZoom: 1.35 }}
        proOptions={{ hideAttribution: true }}
      ></ReactFlow>
      <div className="controls">
        <button title="Zoom in" onClick={() => flow.zoomIn()}>
          <Plus />
        </button>
        <button title="Zoom out" onClick={() => flow.zoomOut()}>
          <Minus />
        </button>
        <button title="Fit to view" onClick={fit}>
          <Scan />
        </button>
        <button
          title="Reset view"
          onClick={() => flow.setCenter(0, 438, { zoom: 1 })}
        >
          <RotateCcw />
        </button>
      </div>
      {selected && (
        <Details
          selected={selected}
          close={() => select("")}
          events={events}
          model={model}
        />
      )}
    </div>
  );
}

export function Workflow({
  turn,
  profile,
  full,
  toggle,
  collapse,
}: {
  turn?: Turn;
  profile: string;
  full: boolean;
  toggle: () => void;
  collapse: () => void;
}) {
  const end = turn?.events.at(-1);
  const status = turn?.error
    ? "failed"
    : end?.stage === "pipeline"
      ? end.status
      : turn
        ? "running"
        : "pending";
  const active = turn?.events.findLast(
    (e) => e.event === "stage_started",
  )?.stage;
  const previous = turn?.events.findLast(
    (e) => e.stage === "retrieve" && e.event === "stage_started",
  );
  const round = Number(previous?.metadata.round || 1);
  return (
    <section
      className={
        "panel workflow" +
        (full ? " full" : "") +
        (status === "failed" ? " stopped" : "")
      }
    >
      {/* full screen covers the app backdrop, so it brings its own */}
      {full && <Grounds className="backdrop" />}
      <div className="bar panelHead">
        <Archivist pose={poseOf(turn)} className="companion" />
        <h2>Live RAG workflow</h2>
        <span className={"badge " + status}>
          {status === "pending"
            ? "Ready"
            : status === "running"
              ? active === "rerank"
                ? "Reranking"
                : active === "generate"
                  ? "Generating"
                  : [
                        "hybrid",
                        "retrieve",
                        "encode",
                        "graph",
                        "raptor",
                      ].includes(active || "")
                    ? "Retrieving"
                    : "Running"
              : statusNames[status]}
        </span>
        <button
          className="push"
          title={full ? "Exit full screen" : "Full screen"}
          onClick={toggle}
        >
          {full ? <Minimize /> : <Maximize />}
        </button>
        {!full && (
          <button className="collapse" title="Hide workflow" onClick={collapse}>
            <PanelRightClose />
          </button>
        )}
      </div>
      <div className="legend">
        {round > 1 && <b>Round {round}</b>}
        {Object.entries(statusNames).map(([status, label]) => (
          <span key={status}>
            <i className={status} />
            {label}
          </span>
        ))}
      </div>
      <ReactFlowProvider>
        <Canvas turn={turn} profile={profile} full={full} />
      </ReactFlowProvider>
    </section>
  );
}
