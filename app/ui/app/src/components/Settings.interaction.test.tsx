import { act, create, type ReactTestInstance } from "react-test-renderer";
import { forwardRef, useImperativeHandle } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Settings as SettingsType } from "@/gotypes";
import { Badge } from "./ui/badge";
import Settings from "./Settings";
import { AccountMenu } from "./AccountMenu";

const mocks = vi.hoisted(() => ({
  resetClaudeMappings: vi.fn(),
  resetChatGPTModels: vi.fn(),
  updateSettings: vi.fn(),
  updateCloudSetting: vi.fn(),
  refetchUser: vi.fn(),
  plan: "pro",
  disconnectUser: vi.fn(),
  isWindows: false,
  queryClient: {
    cancelQueries: vi.fn().mockResolvedValue(undefined),
    getQueryData: vi.fn(),
    setQueryData: vi.fn(),
    invalidateQueries: vi.fn(),
  },
  settings: null as SettingsType | null,
}));

vi.mock("@/components/ClaudeDesktopModelsSettings", () => ({
  ClaudeDesktopModelsSettings: forwardRef(
    function MockClaudeDesktopSettings(_props, ref) {
      useImperativeHandle(ref, () => ({
        resetToDefaults: mocks.resetClaudeMappings,
      }));
      return <section aria-label="Claude settings" />;
    },
  ),
}));

vi.mock("@/components/CodexDesktopModelsSettings", () => ({
  CodexDesktopModelsSettings: forwardRef(
    function MockCodexDesktopSettings(_props, ref) {
      useImperativeHandle(ref, () => ({
        resetToDefaults: mocks.resetChatGPTModels,
      }));
      return <section aria-label="ChatGPT settings" />;
    },
  ),
}));

vi.mock("@headlessui/react", async (importOriginal) =>
  Object.assign(
    {},
    await importOriginal<typeof import("@headlessui/react")>(),
    {
      Transition: "div",
      Dialog: "div",
      DialogPanel: "div",
      DialogTitle: "h2",
      Menu: "div",
      MenuButton: "button",
      MenuItems: "div",
      MenuItem: "div",
    },
  ),
);

vi.mock("@/hooks/useUser", () => ({
  useUser: () => ({
    user: {
      id: "paid-user-id",
      name: "Paid user",
      email: "paid@example.com",
      plan: mocks.plan,
    },
    isAuthenticated: true,
    refreshUser: vi.fn(),
    isRefreshing: false,
    refetchUser: mocks.refetchUser,
    fetchConnectUrl: vi.fn(),
    isLoading: false,
    disconnectUser: mocks.disconnectUser,
  }),
}));

vi.mock("@/hooks/useCloudStatus", () => ({
  useCloudStatus: () => ({
    cloudDisabled: false,
    cloudStatus: { disabled: false, source: "none" },
    isKnown: true,
  }),
}));

vi.mock("@/lib/platform", () => ({
  isWindowsPlatform: () => mocks.isWindows,
}));

vi.mock("@tanstack/react-router", () => ({
  useBlocker: vi.fn(),
}));

vi.mock("@tanstack/react-query", async (importOriginal) => ({
  QueryClient: (await importOriginal<typeof import("@tanstack/react-query")>())
    .QueryClient,
  useQueryClient: () => mocks.queryClient,
  useQuery: ({ queryKey }: { queryKey: string[] }) => {
    if (queryKey[0] === "settings") {
      return {
        data: { settings: mocks.settings },
        isLoading: false,
        error: null,
      };
    }
    return { data: { defaultContextLength: 65_536 } };
  },
  useMutation: ({
    mutationFn,
    onMutate,
    onSuccess,
    onError,
    onSettled,
  }: {
    mutationFn: (value: unknown) => Promise<unknown>;
    onMutate?: (value: unknown) => Promise<unknown>;
    onSuccess?: (result: unknown, value: unknown, context: unknown) => void;
    onError?: (error: unknown, value: unknown, context: unknown) => void;
    onSettled?: (
      result: unknown,
      error: unknown,
      value: unknown,
      context: unknown,
    ) => void;
  }) => {
    const run = async (
      value: unknown,
      callbacks?: { onSuccess?: () => void },
    ) => {
      const context = await onMutate?.(value);
      try {
        const result = await mutationFn(value);
        onSuccess?.(result, value, context);
        callbacks?.onSuccess?.();
        onSettled?.(result, null, value, context);
        return result;
      } catch (error) {
        onError?.(error, value, context);
        onSettled?.(undefined, error, value, context);
        throw error;
      }
    };

    return {
      mutate: (value: unknown, callbacks?: { onSuccess?: () => void }) => {
        void run(value, callbacks);
      },
      mutateAsync: (value: unknown) => run(value),
    };
  },
}));

vi.mock("@/api", () => ({
  getSettings: vi.fn(),
  getInferenceCompute: vi.fn(),
  updateSettings: mocks.updateSettings,
  updateCloudSetting: mocks.updateCloudSetting,
}));

function textContent(node: ReactTestInstance): string {
  return node.children
    .map((child) => (typeof child === "string" ? child : textContent(child)))
    .join("");
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

describe("Settings interactions", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.isWindows = false;
    mocks.plan = "pro";
    mocks.settings = new SettingsType({ ContextLength: 65_536 });
    mocks.updateSettings.mockResolvedValue({ settings: mocks.settings });
    mocks.updateCloudSetting.mockResolvedValue({
      disabled: false,
      source: "none",
    });
    mocks.resetChatGPTModels.mockResolvedValue(true);
    mocks.disconnectUser.mockResolvedValue(undefined);

    vi.stubGlobal("window", {
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      setTimeout: globalThis.setTimeout.bind(globalThis),
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
      open: vi.fn(),
      confirm: vi.fn(() => true),
      location: { reload: vi.fn() },
      OLLAMA_TOOLS: false,
    });
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  });

  it("lets the native thumb track a drag and saves only the final step", async () => {
    const save = deferred<{ settings: SettingsType }>();
    mocks.updateSettings.mockReturnValueOnce(save.promise);
    let renderer;
    try {
      await act(async () => {
        renderer = create(<Settings />);
      });
      const root = renderer!.root;
      const range = root.findByProps({ type: "range" });
      const target = {
        valueAsNumber: 4,
        setPointerCapture: vi.fn(),
        focus: vi.fn(),
      };
      await act(async () => {
        range.props.onPointerDown({
          button: 0,
          pointerId: 1,
          currentTarget: target,
        });
      });
      expect(target.setPointerCapture).not.toHaveBeenCalled();
      for (const step of [3, 2, 1]) {
        target.valueAsNumber = step;
        await act(async () => {
          range.props.onChange({ currentTarget: target });
        });
        expect(range.props.value).toBe(step);
      }
      expect(range.props["aria-valuetext"]).toBe("8k");
      expect(mocks.updateSettings).not.toHaveBeenCalled();
      await act(async () => {
        range.props.onPointerUp({ currentTarget: target });
      });
      expect(mocks.updateSettings).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ ContextLength: 8192 }),
      );
      expect(root.findAllByType(Badge)).toHaveLength(0);
      await act(async () => {
        save.resolve({ settings: new SettingsType({ ContextLength: 8192 }) });
        await save.promise;
      });
      expect(textContent(root.findByType(Badge))).toBe("Saved");
    } finally {
      await act(async () => renderer?.unmount());
      vi.unstubAllGlobals();
    }
  });

  it("discards canceled drags and accepts a keyboard change afterwards", async () => {
    let renderer;
    try {
      await act(async () => {
        renderer = create(<Settings />);
      });
      const range = renderer!.root.findByProps({ type: "range" });
      const currentTarget = { valueAsNumber: 0, focus: vi.fn() };
      await act(async () => {
        range.props.onPointerDown({ button: 0, currentTarget });
      });
      await act(async () => range.props.onChange({ currentTarget }));
      expect(range.props["aria-valuetext"]).toBe("4k");
      await act(async () => range.props.onPointerCancel());
      expect(range.props["aria-valuetext"]).toBe("64k");
      await act(async () => range.props.onPointerUp({ currentTarget }));
      expect(mocks.updateSettings).not.toHaveBeenCalled();
      await act(async () => {
        range.props.onChange({ currentTarget: { valueAsNumber: 5 } });
      });
      expect(mocks.updateSettings).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ ContextLength: 131072 }),
      );
    } finally {
      await act(async () => renderer?.unmount());
      vi.unstubAllGlobals();
    }
  });

  it("locks every control and shows Saved after reset succeeds", async () => {
    const pendingClaudeReset = deferred<boolean>();
    mocks.resetClaudeMappings.mockImplementation(
      () => pendingClaudeReset.promise,
    );

    let renderer;
    try {
      await act(async () => {
        renderer = create(<Settings />);
        await Promise.resolve();
      });

      const resetButton = renderer!.root
        .findAllByType("button")
        .find((button) => textContent(button).includes("Reset to defaults"));
      if (!resetButton) throw new Error("Reset button not found");

      await act(async () => {
        resetButton.props.onClick();
        await Promise.resolve();
      });

      const settingsFieldset = renderer!.root.findByType("fieldset");
      expect(settingsFieldset.props.disabled).toBe(true);
      expect(settingsFieldset.props["aria-busy"]).toBe(true);
      expect(textContent(resetButton)).toContain("Resetting…");
      expect(renderer!.root.findAllByType(Badge)).toHaveLength(0);
      expect(mocks.resetChatGPTModels).toHaveBeenCalledOnce();

      await act(async () => {
        pendingClaudeReset.resolve(true);
        await pendingClaudeReset.promise;
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(renderer!.root.findByType("fieldset").props.disabled).toBe(false);
      expect(renderer!.root.findAllByType(Badge)).toHaveLength(1);
    } finally {
      await act(async () => {
        renderer?.unmount();
        await Promise.resolve();
      });
      vi.unstubAllGlobals();
    }
  });

  it("hides Claude and ChatGPT desktop settings on Windows", async () => {
    mocks.isWindows = true;

    let renderer;
    try {
      await act(async () => {
        renderer = create(<Settings />);
        await Promise.resolve();
      });

      expect(
        renderer!.root.findAllByProps({ "aria-label": "Claude settings" }),
      ).toHaveLength(0);
      expect(
        renderer!.root.findAllByProps({ "aria-label": "ChatGPT settings" }),
      ).toHaveLength(0);

      const resetButton = renderer!.root
        .findAllByType("button")
        .find((button) => textContent(button).includes("Reset to defaults"));
      if (!resetButton) throw new Error("Reset button not found");

      await act(async () => {
        resetButton.props.onClick();
        await vi.waitFor(() => expect(mocks.updateSettings).toHaveBeenCalled());
      });

      expect(mocks.resetClaudeMappings).not.toHaveBeenCalled();
      expect(mocks.resetChatGPTModels).not.toHaveBeenCalled();
    } finally {
      await act(async () => {
        renderer?.unmount();
        await Promise.resolve();
      });
      vi.unstubAllGlobals();
    }
  });

  it("signs out from the sidebar and hides upgrades on paid accounts", async () => {
    let renderer;
    try {
      await act(async () => {
        renderer = create(<AccountMenu />);
        await Promise.resolve();
      });
      expect(textContent(renderer!.root)).toContain("paid@example.com");
      expect(textContent(renderer!.root)).not.toContain("Upgrade");
      expect(textContent(renderer!.root)).toContain("Manage account");
      const signOutButton = renderer!.root
        .findAllByType("button")
        .find((button) => textContent(button) === "Sign out…");
      if (!signOutButton) throw new Error("Sign out button not found");

      await act(async () => {
        signOutButton.props.onClick();
      });
      expect(mocks.disconnectUser).not.toHaveBeenCalled();
      const confirmation = renderer!.root
        .findAllByType("button")
        .find((button) => textContent(button) === "Sign out");
      if (!confirmation) throw new Error("Missing sign-out confirmation");
      await act(async () => {
        await confirmation.props.onClick();
      });

      expect(mocks.disconnectUser).toHaveBeenCalledOnce();
      expect(window.location.reload).toHaveBeenCalledOnce();
    } finally {
      await act(async () => {
        renderer?.unmount();
        await Promise.resolve();
      });
      vi.unstubAllGlobals();
    }
  });
});
