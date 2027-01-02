// What Go sends the page, as Go's types in app/ui encode them. Keep these in
// step with the Go by hand.

// Block is one part of a transcript (app/ui/chats.go).
export type Block = {
  id: string;
  // An update is only the page's: a model updated from the chat.
  kind:
    | "user"
    | "text"
    | "thinking"
    | "tool"
    | "error"
    | "notice"
    | "end"
    | "update";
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
  // as signing in: kind is one of catalog.Problem's, or review, and model
  // the one that failed.
  problem?: {
    model?: string;
    kind: string;
    title: string;
    detail?: string;
    link?: string;
    url?: string;
  };
  // files are what a user block's message came with.
  files?: Attached[];
  // changes are the files the reply an end block closes changed.
  changes?: Changed[];
  // stats are how the reply an end block closes went (ui.Stats), if the app
  // knew.
  stats?: Stats;
};

// Code is a request as an API takes it (ui.Code).
export type Code = { url: string; body: string };

// Times are in milliseconds.
export type Stats = {
  requests: number;
  reason?: string;
  prompt?: number;
  cached?: number;
  reply?: number;
  load?: number;
  promptTime?: number;
  replyTime?: number;
  total?: number;
};

// A reply uses absolute paths for files outside its folder. Git changes
// are relative to the chat's folder (ui.Changed).
export type Changed = {
  folder?: string;
  path: string;
  added: number;
  removed: number;
  state?: "new" | "deleted";
  patch?: string;
};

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
  // downloading says its model is downloading, to answer.
  downloading?: boolean;
  // naming says the title is the first message's until the model names it.
  naming?: boolean;
  folder?: string;
  model?: string;
  effort?: string;
  mode: "ask" | "auto";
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
  // empty chats have nothing said in them yet, and aren't listed.
  empty?: boolean;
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
  // context is how full the model's window is, in tokens. Earlier messages
  // are summarized once it reaches limit.
  context?: { used: number; window: number; limit: number };
};

// Usage is how full a model's window is with a chat, in tokens, and with what.
// What isn't known is left out (ui.Usage).
export type Usage = NonNullable<Summary["context"]> & {
  system?: number;
  tools?: number;
};

type Transcript = {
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
  webSearch: boolean;
  agent: boolean;
  // developer shows what each reply sent, and how it went.
  developer: boolean;
  // appearance is light or dark, or "" for the computer's own.
  appearance: "" | "light" | "dark";
};

export type Page =
  | "chat"
  | `chat/${string}`
  | "new"
  | "incognito"
  | "settings"
  | "models"
  | "apps";

// An update is already downloaded. Its version can be unknown at startup.
export type AppUpdate = { current: string; version: string };

// AppState is app.state's result.
export type AppState = {
  user: { name: string; firstName: string; home: string };
  prefs: Prefs;
  cloudOff?: boolean;
  // folder is where new chats work.
  folder: string;
  onboarding: boolean;
  page: Page | "";
  host: {
    folders: boolean;
    files: boolean;
    updates: boolean;
    reveal: boolean;
  };
  update?: AppUpdate;
};

// The operating system can require the person to allow startup there.
export type LoginStatus = { enabled: boolean; locked?: boolean };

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
  // managedBy is who runs the server, on Linux. readOnly says the app can't
  // change how it runs.
  managedBy?: "app" | "user" | "system" | "external" | "remote" | "none";
  readOnly?: boolean;
};

// Model is one of the model menu's (catalog.Model).
export type Model = {
  name: string;
  label: string;
  cloud: boolean;
  installed: boolean;
  size?: number;
  download?: number;
  recommended?: boolean;
  also?: string[];
};

// Efforts are how hard a model can think, and how hard it thinks unless
// told. auto says Auto works with it (ui.Efforts).
export type Efforts = {
  levels: string[];
  default?: string;
  auto?: boolean;
};

// Found is a chat where some text was said, and the line around it.
export type Found = { id: string; text: string };

export type Models = { models: Model[] };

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
  | { seq: number; type: "app.update"; update: AppUpdate }
  | { seq: number; type: "app.show"; page: Page }
  | { seq: number; type: "view.toggle"; name: string }
  | { seq: number; type: "window.full"; on: boolean };

// Launched is an app started from a terminal, with its command (ui.Launched).
export type Launched = {
  id: string;
  name: string;
  description: string;
  installed: boolean;
  command: string;
};
