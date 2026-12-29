// Type declarations for webview API functions

interface ImageData {
  filename: string;
  dataURL: string; // base64 encoded file data
}

interface MenuItem {
  label: string;
  enabled?: boolean;
  separator?: boolean;
}

interface ClaudeDesktopStatus {
  supported: boolean;
  used: boolean;
  installed: boolean;
  configured?: boolean;
  connected: boolean;
  running: boolean;
  startFailed: boolean;
  portConflict: boolean;
  gatewayPort?: number;
  routedRequests?: number;
  error?: string;
  autoMode?: boolean;
  modelSource?: "user" | "endpoint" | "fallback";
  maxModels?: number;
  models?: ClaudeDesktopModelStatus[];
  mappings?: ClaudeDesktopMappingStatus[];
}

interface ClaudeDesktopMappingStatus {
  routeId: string;
  routeName: string;
  model?: string;
}

interface ClaudeDesktopModelStatus {
  name: string;
  displayName: string;
  description?: string;
  cloud?: boolean;
  selected: boolean;
  autoMode?: boolean;
  availability?: "unknown" | "available" | "unavailable";
  reason?:
    | "cloud_off"
    | "sign_in_required"
    | "upgrade_required"
    | "verification_unavailable"
    | "model_not_installed";
  requiredPlan?: string;
}

interface ClaudeDesktopActionResult {
  status: ClaudeDesktopStatus;
  error?: string;
  mappingsApplied?: boolean;
  restartConfirmationRequired?: boolean;
}

interface CodexDesktopStatus {
  used?: boolean;
  supported: boolean;
  installed: boolean;
  connected: boolean;
  disconnectPending?: boolean;
  running: boolean;
  model?: string;
  models?: string[];
  maxModels?: number;
  requests?: number;
}

interface CodexDesktopActionResult {
  status: CodexDesktopStatus;
  error?: string;
  restartConfirmationRequired?: boolean;
}

interface CodexDesktopModelsSettings {
  supported: boolean;
  installed: boolean;
  connected: boolean;
  running: boolean;
  usesDefaults: boolean;
  selected: string[];
  available: string[];
  models?: CodexDesktopModelStatus[];
  maxModels: number;
}

interface CodexDesktopModelStatus {
  name: string;
  displayName: string;
  description?: string;
  recommended?: boolean;
  selected: boolean;
  availability?: "unknown" | "available" | "unavailable";
  reason?:
    | "cloud_off"
    | "sign_in_required"
    | "upgrade_required"
    | "verification_unavailable"
    | "model_not_installed";
  requiredPlan?: string;
}

interface CodexDesktopModelsSettingsResult {
  settings: CodexDesktopModelsSettings;
  error?: string;
  warning?: string;
  restartConfirmationRequired?: boolean;
}

type ClaudeDesktopInstallResult = "opened" | "cancelled" | "failed";
type CodexDesktopInstallResult = "opened" | "cancelled" | "failed";

interface WebviewAPI {
  selectMedia: (kind: "image" | "audio" | "media") => Promise<ImageData | null>;
  saveSpeech: (base64: string) => Promise<boolean | null>;
  selectFile: () => Promise<ImageData | null>;
  selectMultipleFiles: () => Promise<ImageData[] | null>;
  selectModelsDirectory: () => Promise<string | null>;
  selectWorkingDirectory: () => Promise<
    (import("@/api").ProjectPreview & { id: string }) | null
  >;
}

type NativeAction = () => void | Promise<void>;
type NativeCallback<T> = (result: T | null | { error: string }) => void;

declare global {
  interface Window {
    webview?: Partial<WebviewAPI>;
    selectFiles?: NativeAction;
    selectMedia?: (kind: "image" | "audio" | "media") => Promise<void>;
    saveSpeech?: (base64: string) => Promise<void>;
    __selectMediaCallback?: NativeCallback<ImageData>;
    __saveSpeechCallback?: NativeCallback<boolean>;
    selectModelsDirectory?: NativeAction;
    selectWorkingDirectory?: NativeAction;
    __selectFilesCallback?: NativeCallback<ImageData[]>;
    __selectModelsDirectoryCallback?: NativeCallback<string>;
    __selectWorkingDirectoryCallback?: NativeCallback<
      NonNullable<Awaited<ReturnType<WebviewAPI["selectWorkingDirectory"]>>>
    >;
    ready?: NativeAction;
    resize?: (width: number, height: number) => void;
    setContextMenuItems?: (items: MenuItem[]) => void;
    handleContextMenuResult?: (selected: string | null) => void;
    decideProjectEdit?: (id: string, allowed: boolean) => Promise<boolean>;
    previewProject?: (id: string) => Promise<import("@/api").ProjectPreview>;
    disconnectProject?: (id: string) => Promise<void>;
    drag?: () => void;
    doubleClick?: () => void;
    activateOllama?: () => void;
    getClaudeDesktopConnectionSummary?: () => Promise<ClaudeDesktopStatus>;
    getClaudeDesktopRequestCount?: () => Promise<number>;
    setClaudeDesktopConnected?: (
      enabled: boolean,
      restartConfirmed: boolean,
    ) => Promise<ClaudeDesktopActionResult>;
    prepareClaudeDesktopConnection?: () => Promise<ClaudeDesktopActionResult>;
    openClaudeDesktop?: () => Promise<string>;
    markCodexDesktopIntegrationUsed?: () => Promise<string>;
    getCodexDesktopStatus?: () => Promise<CodexDesktopStatus>;
    getCodexDesktopRequestCount?: () => Promise<number>;
    setCodexDesktopConnected?: (
      enabled: boolean,
      restartConfirmed: boolean,
    ) => Promise<CodexDesktopActionResult>;
    installCodexDesktop?: () => Promise<CodexDesktopInstallResult>;
    applyCodexDesktopModels?: (
      models: string[],
      restartConfirmed: boolean,
    ) => Promise<CodexDesktopModelsSettingsResult>;
    resetCodexDesktopModels?: () => Promise<CodexDesktopModelsSettingsResult>;
    installClaudeDesktop?: () => Promise<ClaudeDesktopInstallResult>;
    applyClaudeDesktopMappings?: (
      mappings: Record<string, string>,
      restartConfirmed: boolean,
    ) => Promise<ClaudeDesktopActionResult>;
    resetClaudeDesktopMappings?: (
      restartConfirmed: boolean,
    ) => Promise<ClaudeDesktopActionResult>;
    setClaudeDesktopAutoMode?: (
      enabled: boolean,
      restartConfirmed: boolean,
    ) => Promise<ClaudeDesktopActionResult>;
    setOnboardingWindow?: (enabled: boolean) => void;
    menu?: (items: MenuItem[]) => Promise<string | null>;
    OLLAMA_TOOLS?: boolean;
    OLLAMA_WEBSEARCH?: boolean;
    OLLAMA_PREVIEW?: boolean;
    OLLAMA_PLATFORM?: "darwin" | "windows";
  }

  namespace JSX {
    interface IntrinsicElements {
      input: React.DetailedHTMLProps<
        React.InputHTMLAttributes<HTMLInputElement> & {
          webkitdirectory?: string;
          directory?: string;
        },
        HTMLInputElement
      >;
    }
  }

  interface File {
    readonly webkitRelativePath: string;
  }
}

export type {
  ClaudeDesktopActionResult,
  ClaudeDesktopInstallResult,
  ClaudeDesktopMappingStatus,
  ClaudeDesktopModelStatus,
  ClaudeDesktopStatus,
  CodexDesktopActionResult,
  CodexDesktopInstallResult,
  CodexDesktopModelsSettings,
  CodexDesktopModelStatus,
  CodexDesktopModelsSettingsResult,
  CodexDesktopStatus,
  NativeAction,
  NativeCallback,
  ImageData,
  WebviewAPI,
};
