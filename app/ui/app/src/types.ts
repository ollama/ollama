// What Go sends the page, as Go's types in app/ui encode them. Keep these in
// step with the Go by hand.

// Block is one part of a transcript (app/ui/chats.go).
export type Block = {
  id: string;
  kind: "user" | "text" | "thinking" | "tool" | "error" | "notice" | "end";
  // Unix milliseconds.
  time?: number;
  text?: string;
  name?: string;
  args?: Record<string, unknown>;
  // A tool: waiting, running, done, failed, denied or skipped. A notice:
  // running, done, failed or skipped.
  state?: string;
  // away says a command went on in the background.
  away?: boolean;
  output?: string;
  review?: Review;
  patch?: string;
  // always says what always allowing a waiting call covers, if it can be
  // allowed more than once.
  always?: string;
  model?: string;
  local?: boolean;
  // problem is set on an error the person can do something about, such
  // as signing in: kind is signin, plan, billing, limit, missing or server.
  problem?: {
    kind: string;
    title: string;
    detail?: string;
    link?: string;
    url?: string;
  };
  // files are what a user block's message came with.
  files?: Attached[];
  // changes are the files the reply an end block closes changed.
  changes?: Changes;
};

// Changes are files a reply, or a whole chat, changed
// (app/ui/changes.go). undone says they were put back.
// Changes are what a reply changed, or what the chat's folder has, which
// in a Git repository (repo) is what changed since the last commit.
export type Changes = { files: Changed[]; undone?: boolean; repo?: boolean };

export type Changed = {
  path: string;
  added: number;
  removed: number;
  state?: "new" | "deleted";
  patch?: string;
};

// PutBack says how putting files back went: how many were, and the ones
// left alone, as they've changed since.
export type PutBack = { files: number; skipped?: string[] };

// Queued is a message the model hasn't got to yet.
export type Queued = { id: string; text: string; files?: Outgoing[] };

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
  // naming says the title is the first message's until the model names it.
  naming?: boolean;
  folder?: string;
  model?: string;
  local?: boolean;
  status?: "" | "working" | "waiting" | "done" | "failed" | "stopped";
  note?: string;
  actions?: number;
  started: string;
  updated: string;
  // pinned chats stay at the top of the list, and archived ones are out of
  // it, until the person sends one a message.
  pinned?: boolean;
  archived?: boolean;
  // incognito chats aren't kept or listed (ui.Summary).
  incognito?: boolean;
  // changed counts the files its replies changed, or in a Git repository,
  // the files changed since the last commit, and branch is the branch it's on.
  changed?: number;
  branch?: string;
  // worktree says a new chat is to work in a worktree of its folder, and from
  // is the folder a chat's worktree was made from. gone says its folder isn't
  // there anymore.
  worktree?: boolean;
  from?: string;
  gone?: boolean;
  // edited is the block of the message last edited, while that can be
  // undone.
  edited?: string;
  // context is how full the model's window is, in tokens. Earlier messages
  // are summarized once it reaches limit.
  context?: { used: number; window: number; limit: number };
};

// Usage is how full a model's window is with a chat, in tokens, and how the
// model runs. What isn't known is left out (ui.Usage).
export type Usage = NonNullable<Summary["context"]> & {
  system?: number;
  tools?: number;
  speed?: number;
  cloud?: boolean;
  quantization?: string;
  size?: number;
  gpu?: number;
  machine?: string;
  memory?: number;
};

export type Transcript = {
  chat: Summary;
  blocks: Block[];
  queued?: Queued[];
};

// Snapshot is a chat as of event seq.
export type Snapshot = Transcript & { seq: number };

// Prefs are what new messages run with. Agent mode lets chats work with files
// and commands in a folder.
export type Prefs = {
  model: string;
  effort: string;
  mode: "ask" | "auto";
  webSearch: boolean;
  agent: boolean;
};

export type Page =
  "chat" | `chat/${string}` | "new" | "incognito" | "settings" | "apps";

// AppState is app.state's result.
export type AppState = {
  user: { name: string; firstName: string; home: string };
  prefs: Prefs;
  // folder is where new chats work.
  folder: string;
  onboarding: boolean;
  page: Page | "";
  host: {
    folders: boolean;
    files: boolean;
    apps: boolean;
    updates: boolean;
    reveal: boolean;
  };
  update: boolean;
  // here says models that aren't in the cloud run on this computer.
  here: boolean;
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
// Efforts are how hard a model can think. auto says Auto works with it
// (ui.Efforts).
export type Efforts = { levels: string[]; default?: string; auto?: boolean };

// Found is a chat where some text was said, and the line around it.
export type Found = { id: string; text: string };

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
  | {
      seq: number;
      type: "chat.output";
      id: string;
      block: string;
      output: string;
    }
  | { seq: number; type: "chat.replaced"; id: string; blocks: Block[] }
  | { seq: number; type: "chat.queued"; id: string; queued: Queued[] }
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
