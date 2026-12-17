// What Go sends the page, as Go's types in app/ui encode them. Keep these in
// step with the Go by hand.

// Block is one part of a transcript (app/ui/chats.go).
export type Block = {
  id: string;
  kind: "user" | "text" | "thinking" | "tool" | "error" | "end";
  // Unix milliseconds.
  time?: number;
  text?: string;
  name?: string;
  args?: Record<string, unknown>;
  // A tool: waiting, running, done, failed, denied or skipped.
  state?: string;
  output?: string;
  review?: Review;
  patch?: string;
  // always says what always allowing a waiting call covers, if it can be
  // allowed more than once.
  always?: string;
  model?: string;
  local?: boolean;
  // problem is set on an error the person can do something about, such
  // as signing in: kind is signin, plan, billing or limit.
  problem?: {
    kind: string;
    title: string;
    detail?: string;
    link?: string;
    url?: string;
  };
  // files are what a user block's message came with.
  files?: Attached[];
};

// Attached is a file a message came with (app/ui/files.go): its name, its
// path when it has one, and for an image a small copy, as a data URL.
export type Attached = { name: string; path?: string; thumb?: string };

// Outgoing is a file on its way with a message: one chosen, by its path,
// or one pasted or dropped, as base64 data.
export type Outgoing = Attached & { data?: string };

export type Review = {
  model: string;
  outcome: string;
  risk_level?: string;
  user_authorization?: string;
  rationale: string;
};

// Summary is a chat as lists show it.
export type Summary = {
  id: string;
  title: string;
  folder?: string;
  model?: string;
  local?: boolean;
  status?: "" | "working" | "waiting" | "done" | "failed" | "stopped";
  note?: string;
  actions?: number;
  started: string;
  updated: string;
  // incognito chats aren't kept or listed (ui.Summary).
  incognito?: boolean;
};

export type Transcript = { chat: Summary; blocks: Block[] };

// Snapshot is a chat as of event seq.
export type Snapshot = Transcript & { seq: number };

// Prefs are what new messages run with.
export type Prefs = {
  model: string;
  effort: string;
  mode: "ask" | "auto";
  folder: string;
};

export type Page = "chat" | "new" | "incognito" | "settings" | "apps";

// AppState is app.state's result.
export type AppState = {
  user: { name: string; firstName: string };
  prefs: Prefs;
  // main is the main chat; every other chat is a side chat.
  main: string;
  onboarding: boolean;
  page: Page | "";
  host: { folders: boolean; files: boolean; apps: boolean; updates: boolean };
  update: boolean;
};

// Ollama is how Ollama runs: today's settings.
export type Ollama = {
  cloud: boolean;
  cloudLocked?: boolean;
  expose: boolean;
  models: string;
  modelsDefault?: boolean;
  contextLength: number;
  defaultContextLength?: number;
  autoUpdate: boolean;
};

// Model is one of the model menu's (catalog.Model).
export type Model = {
  name: string;
  label: string;
  description?: string;
  cloud: boolean;
  installed: boolean;
  size?: number;
  context?: number;
  plan?: string;
  recommended?: boolean;
};

// Efforts are how hard a model can think, and how hard it thinks unless
// told (ui.Efforts).
export type Efforts = { levels: string[]; default?: string };

export type Models = { models: Model[]; machine?: string; memory?: number };

export type Account = {
  signedIn: boolean;
  name?: string;
  email?: string;
  plan?: string;
  // avatar is their picture on ollama.com, if they have one.
  avatar?: string;
  signinUrl?: string;
};

// Pull is how far a model's download has got.
export type Pull = {
  model: string;
  completed?: number;
  total?: number;
  done?: boolean;
  error?: string;
};

// Event is what Go tells the page (app/ui).
export type Event =
  | { seq: number; type: "chat.changed"; chat: Summary }
  | { seq: number; type: "chat.deleted"; id: string }
  | { seq: number; type: "chat.block"; id: string; block: Block }
  | { seq: number; type: "chat.text"; id: string; block: string; delta: string }
  | ({ seq: number; type: "model.pull" } & Pull)
  | { seq: number; type: "app.update"; ready: boolean }
  | { seq: number; type: "app.show"; page: Page }
  | { seq: number; type: "view.toggle"; name: string };

// Apps: Claude Desktop and ChatGPT (app/cmd/app/apps_darwin.go), and the
// apps started from a terminal (app/ui/apps.go).
type Launched = {
  id: string;
  name: string;
  description: string;
  installed: boolean;
  command: string;
};

export type AppList = { connected: string[]; launched: Launched[] };

type ClaudeModel = {
  name: string;
  displayName: string;
  description?: string;
  cloud: boolean;
  selected: boolean;
  autoMode: boolean;
  availability: string;
  reason?: string;
  requiredPlan?: string;
};

export type Claude = {
  supported: boolean;
  used: boolean;
  installed: boolean;
  configured: boolean;
  connected: boolean;
  running: boolean;
  startFailed: boolean;
  portConflict: boolean;
  gatewayPort?: number;
  routedRequests: number;
  error?: string;
  autoMode: boolean;
  modelSource?: string;
  models?: ClaudeModel[];
  mappings?: { routeId: string; routeName: string; model?: string }[];
};

export type ClaudeResult = {
  status: Claude;
  error?: string;
  mappingsApplied?: boolean;
  restartConfirmationRequired?: boolean;
};

type ChatGPTStatus = {
  used: boolean;
  supported: boolean;
  installed: boolean;
  connected: boolean;
  disconnectPending?: boolean;
  running: boolean;
  model?: string;
  models?: string[];
  maxModels: number;
  requests: number;
};

export type ChatGPTModels = {
  settings: {
    supported: boolean;
    installed: boolean;
    connected: boolean;
    running: boolean;
    usesDefaults: boolean;
    selected: string[];
    available: string[];
    models: {
      name: string;
      displayName: string;
      description?: string;
      recommended?: boolean;
      selected: boolean;
      availability: string;
      reason?: string;
      requiredPlan?: string;
    }[];
    maxModels: number;
  };
  error?: string;
  warning?: string;
  restartConfirmationRequired?: boolean;
};

export type ChatGPT = { status: ChatGPTStatus; models: ChatGPTModels };

export type ChatGPTResult = {
  status: ChatGPTStatus;
  error?: string;
  restartConfirmationRequired?: boolean;
};
