import Logo from "@/components/Logo";
import { RecentChats } from "./RecentChats";
import { readDraft, saveDraft } from "@/lib/chatSession";
import { focusComposerFromPage } from "@/lib/keyboard";
import { ModelPicker } from "@/components/ModelPicker";
import { WebSearchButton } from "@/components/WebSearchButton";
import { MediaPreview } from "@/components/MediaPreview";
import { isImageFile, mediaType } from "@/utils/imageUtils";
import {
  useRef,
  useState,
  useEffect,
  useLayoutEffect,
  useMemo,
  useCallback,
} from "react";
import { useIsStreaming, useCancelMessage } from "@/hooks/useChats";
import { useSelectedModel } from "@/hooks/useSelectedModel";
import {
  useHasVisionCapability,
  useHasToolsCapability,
} from "@/hooks/useModelCapabilities";
import { useUser } from "@/hooks/useUser";
import { DisplayLogin } from "@/components/DisplayLogin";
import { ErrorEvent, Message } from "@/gotypes";
import { useSettings } from "@/hooks/useSettings";
import { useCloudStatus } from "@/hooks/useCloudStatus";
import { attachmentURL, type ChatAttachment, type ProjectAccess } from "@/api";
import { useFeaturedModels } from "@/hooks/useFeaturedModels";
import { useModelCapabilities } from "@/hooks/useModelCapabilities";
import { catalogKey } from "@/lib/modelCatalog";
import { reasoningChoices, reasoningValue } from "@/lib/reasoning";
import { CloudReview, ProjectControls } from "./ProjectControls";
import { useProject } from "@/hooks/useProject";
import { SkillPicker } from "./SkillPicker";
import { projectTool } from "@/lib/projectTools";
import { skillCommand, selectSkill } from "@/lib/skillCommand";
import { useSkills } from "@/hooks/useSkills";
import { ContextMeter } from "./ContextMeter";
import { ThinkButton, type ReasoningControl } from "./ThinkButton";
import { useModelPreferences } from "@/hooks/useModelPreferences";
import { ErrorMessage } from "./ErrorMessage";
import { desktopFile, isAudioFile, processFiles } from "@/utils/fileValidation";
import { PaperClipIcon } from "@heroicons/react/24/outline";

interface MessageInput {
  content: string;
  attachments: Array<{
    id: string;
    filename: string;
    data?: Uint8Array;
    originalID?: number;
    size?: number;
    originalData?: number[]; // Preview only. Edits reuse the attachment in the store.
  }>;
  fileErrors: Array<{ filename: string; error: string }>;
}

interface ChatFormProps {
  history?: Message[];
  sendError?: ErrorEvent | null;
  onSubmit: (
    message: string,
    options: {
      attachments?: ChatAttachment[];
      index?: number;
      webSearch?: boolean;
      project?: ProjectAccess;
      skill?: string;
      shareContext?: boolean;
      think?: boolean | string;
    },
  ) => void;
  chatId?: string;
  isDownloadingModel?: boolean;
  isDisabled?: boolean;
  // Editing props - when provided, ChatForm enters edit mode
  editingMessage?: {
    content: string;
    index: number;
    originalMessage: Message;
  } | null;
  onCancelEdit?: () => void;
  onFilesReceived?: (
    callback: (
      files: Array<{ filename: string; data: Uint8Array; type?: string }>,
      errors: Array<{ filename: string; error: string }>,
    ) => void,
  ) => void;
}

function ChatForm({
  onSubmit,
  history = [],
  sendError,
  chatId = "new",
  isDownloadingModel = false,
  isDisabled = false,
  editingMessage,
  onCancelEdit,
  onFilesReceived,
}: ChatFormProps) {
  const [message, setMessage] = useState<MessageInput>(() => ({
    content: readDraft(chatId),
    attachments: [],
    fileErrors: [],
  }));
  const [isEditing, setIsEditing] = useState<boolean>(false);
  const compositionEndTimeoutRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const isStreaming = useIsStreaming(chatId);
  const cancelMessage = useCancelMessage();
  const isDownloading = isDownloadingModel;
  const { selectedModel } = useSelectedModel();
  const hasVisionCapability = useHasVisionCapability(selectedModel?.model);
  const { isAuthenticated, isLoading: isLoadingUser } = useUser();
  const [loginPromptFeature, setLoginPromptFeature] = useState<
    "webSearch" | "turbo" | null
  >(null);
  const [fileUploadError, setFileUploadError] = useState<ErrorEvent | null>(
    null,
  );

  const {
    settings: {
      webSearchEnabled: webSearchSetting,
      thinkEnabled,
      thinkLevel: settingsThinkLevel,
    },
    settingsData,
    setSettings,
  } = useSettings();
  const { cloudDisabled } = useCloudStatus();

  const hasTools = useHasToolsCapability(selectedModel?.model);
  const { project, updateProject } = useProject(chatId);
  const [confirmCloud, setConfirmCloud] = useState(false);
  const modelName = selectedModel?.model ?? "";
  const preferences = useModelPreferences(modelName);
  const { data: details, isLoading: checkingModel } =
    useModelCapabilities(modelName);
  const hasAudio = details?.capabilities?.includes("audio") ?? false;
  const unsupported = (name: string) => {
    if (checkingModel) return;
    if (!hasAudio && isAudioFile(name))
      return "Choose a model with audio input";
    if (!hasVisionCapability && isImageFile(name))
      return "Choose a model with vision";
  };
  const { data: featured } = useFeaturedModels();
  const recommendation = featured?.find(
    (m) => catalogKey(m.model) === catalogKey(modelName),
  );
  const remote = !!(selectedModel?.isCloud() || details?.remote);
  const { name: command, prefix } = skillCommand(message.content);
  const skills = useSkills(!!command);
  const skill = command
    ? skills.data?.find((s) => s.name === command)
    : undefined;
  // Keep the command in the draft and transcript while presenting it once as
  // a removable skill in the editor.
  const skillPrefix =
    skill && prefix === undefined
      ? message.content.slice(0, skill.name.length + 2)
      : "";
  const editorContent = message.content.slice(skillPrefix.length);
  const projectHistory = useMemo(
    () =>
      history.some(
        (m) =>
          m.projectName ||
          m.skillName ||
          m.tool_calls?.some((call) => projectTool(call.function.name)),
      ),
    [history],
  );
  const listingOnly = !!project && !!details?.capabilities?.length && !hasTools;
  const needsSharing = remote && !!(project || projectHistory || skill);
  const shared = !!project?.id && project.sharedModel === modelName;
  const needsReview = needsSharing && (!shared || !!skill);
  useEffect(() => {
    setConfirmCloud(false);
  }, [chatId, modelName, project?.id, skill?.name]);
  const reasoning = reasoningChoices(
    modelName,
    details,
    recommendation?.thinking,
  );
  const level = reasoningValue(
    reasoning,
    settingsThinkLevel,
    thinkEnabled,
    preferences.values.think,
  );
  const exclusiveTools = /^deepseek-v3\.1/i.test(modelName);
  const webSearchEnabled =
    webSearchSetting && !(exclusiveTools && level === true);
  const reasoningControl: ReasoningControl | undefined =
    preferences.ready &&
    reasoning &&
    level !== undefined &&
    !(exclusiveTools && project)
      ? {
          options: reasoning,
          value: level,
          customized: preferences.values.think !== undefined,
          onChange: (think) => preferences.update({ think }),
        }
      : undefined;

  useEffect(() => {
    if (cloudDisabled && webSearchSetting) {
      setSettings({ WebSearchEnabled: false });
    }
  }, [cloudDisabled, webSearchSetting, setSettings]);

  const removeFile = (index: number) => {
    setMessage((prev) => ({
      ...prev,
      attachments: prev.attachments.filter((_, i) => i !== index),
    }));
  };

  const removeFileError = (index: number) => {
    setMessage((prev) => ({
      ...prev,
      fileErrors: prev.fileErrors.filter((_, i) => i !== index),
    }));
  };

  // Create stable callback for file handling
  const handleFilesReceived = useCallback(
    (
      files: Array<{ filename: string; data: Uint8Array; type?: string }>,
      errors: Array<{ filename: string; error: string }> = [],
    ) => {
      if (files.length > 0) {
        setFileUploadError(null);

        const newAttachments = files.map((file) => ({
          id: crypto.randomUUID(),
          filename: file.filename,
          data: file.data,
        }));

        setMessage((prev) => ({
          ...prev,
          attachments: [...prev.attachments, ...newAttachments],
        }));
      }

      // Add validation errors to form state
      if (errors.length > 0) {
        setMessage((prev) => ({
          ...prev,
          fileErrors: [...prev.fileErrors, ...errors],
        }));
      }
    },
    [],
  );

  useEffect(() => {
    if (onFilesReceived) {
      onFilesReceived(handleFilesReceived);
    }
  }, [onFilesReceived, handleFilesReceived]);

  // Determine if login banner should be shown
  const shouldShowLoginBanner =
    !cloudDisabled &&
    !isLoadingUser &&
    !isAuthenticated &&
    ((!skill && !project && !projectHistory && webSearchEnabled && hasTools) ||
      remote);

  // Determine which feature to highlight in the banner
  const getActiveFeatureForBanner = () => {
    if (cloudDisabled) return null;
    if (!isAuthenticated) {
      if (loginPromptFeature) return loginPromptFeature;
      if (remote) return "turbo";
      if (webSearchEnabled) return "webSearch";
    }
    return null;
  };

  const activeFeatureForBanner = getActiveFeatureForBanner();

  // Clear loginPromptFeature when user becomes authenticated or no features are enabled
  useEffect(() => {
    if (
      isAuthenticated ||
      cloudDisabled ||
      (!webSearchEnabled && !!selectedModel?.isCloud())
    ) {
      setLoginPromptFeature(null);
    }
  }, [isAuthenticated, webSearchEnabled, selectedModel, cloudDisabled]);

  const beforeEdit = useRef<MessageInput | null>(null);
  useLayoutEffect(() => {
    if (editingMessage) {
      beforeEdit.current ??= message;
      setMessage({
        content: editingMessage.content,
        attachments: (editingMessage.originalMessage?.attachments ?? []).map(
          (att) => ({
            id: crypto.randomUUID(),
            filename: att.filename,
            originalID: att.id,
            size: att.size,
            originalData: att.data,
          }),
        ),
        fileErrors: [],
      });
    } else if (beforeEdit.current) {
      setMessage(beforeEdit.current);
      beforeEdit.current = null;
    }
    // Snapshot only when switching to an edit, never while typing.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editingMessage]);

  useLayoutEffect(() => {
    const field = textareaRef.current;
    if (!field) return;
    field.style.height = "auto";
    field.style.height = Math.min(field.scrollHeight, 24 * 8) + "px";
  }, [editorContent]);

  useEffect(() => {
    if (
      editingMessage &&
      !isDisabled &&
      !document.querySelector('[role="dialog"]')
    ) {
      textareaRef.current?.focus({ preventScroll: true });
    }
  }, [editingMessage, isDisabled]);

  const focusChatFormInput = () => {
    textareaRef.current?.focus({ preventScroll: true });
  };

  // Global keyboard and paste event handlers
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const source = e.target as HTMLElement;
      if (
        e.defaultPrevented ||
        source.closest(
          'input, [role="menu"], [role="dialog"], [contenteditable="true"]',
        )
      )
        return;
      // Handle escape key for canceling
      if (e.key === "Escape") {
        e.preventDefault();
        if (editingMessage && onCancelEdit) {
          onCancelEdit();
        } else if (isStreaming) {
          cancelMessage(chatId);
        }
        return;
      }

      // Handle paste shortcuts
      const isPasteShortcut = (e.ctrlKey || e.metaKey) && e.key === "v";
      if (isPasteShortcut) {
        focusComposerFromPage(textareaRef.current, source);
        return;
      }

      // Let the first keystroke focus the composer. Opening a chat for reading
      // should not keep the WebView repainting a blinking caret.
      if (
        !source.closest("button, a, [role=button]") &&
        (e.key.length === 1 || e.key === "Dead" || e.key === "Process") &&
        !e.ctrlKey &&
        !e.metaKey &&
        (!e.altKey || e.key === "Dead")
      ) {
        focusComposerFromPage(textareaRef.current, source);
      }
    };

    const handlePaste = (e: ClipboardEvent) => {
      if (!e.defaultPrevented && e.target instanceof HTMLElement)
        focusComposerFromPage(textareaRef.current, e.target);
    };

    window.addEventListener("keydown", handleKeyDown);
    document.addEventListener("paste", handlePaste);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("paste", handlePaste);
    };
  }, [isStreaming, editingMessage, onCancelEdit, cancelMessage, chatId]);

  const canSend = Boolean(
    message.content.trim() &&
      !isDisabled &&
      selectedModel &&
      !preferences.loading &&
      !preferences.saving &&
      (!project || project.id) &&
      !(command && skills.isLoading) &&
      !(checkingModel && (project || skill || projectHistory)) &&
      !(message.attachments.length && checkingModel) &&
      !message.attachments.some((a) => unsupported(a.filename)) &&
      !message.fileErrors.length &&
      !shouldShowLoginBanner &&
      !(cloudDisabled && remote),
  );
  const handleSubmit = () => {
    if (!canSend || isStreaming || isDownloading) return;
    if (needsReview) {
      setConfirmCloud(true);
      return;
    }
    submitMessage(false);
  };
  const submitMessage = (remember: boolean) => {
    setConfirmCloud(false);
    if (!canSend || isStreaming || isDownloading) return;
    if (remember) updateProject({ sharedModel: modelName });

    // Keep incompatible attachments in the draft until the user resolves them.
    const attachmentsToSend: ChatAttachment[] = message.attachments.map(
      (att) => ({
        filename: att.filename,
        id: att.originalID,
        size: att.size,
        data: att.data ?? new Uint8Array(0),
      }),
    );

    const useWebSearch =
      !project &&
      !skill &&
      !projectHistory &&
      hasTools &&
      webSearchEnabled &&
      !cloudDisabled;

    onSubmit(message.content, {
      attachments: attachmentsToSend,
      webSearch: useWebSearch,
      skill: skill?.name,
      think: exclusiveTools && project ? false : level,
      shareContext: needsSharing || undefined,
      project: project && {
        ...project,
        allowEdits: project.allowEdits && !listingOnly,
        sharedModel: remember ? modelName : project.sharedModel,
      },
    });
    // A new conversation unmounts only once the server accepts the first turn.
    if (editingMessage || chatId === "new") return;
    saveDraft(chatId, "");
    // Clear composition after successful submission
    setMessage({
      content: "",
      attachments: [],
      fileErrors: [],
    });

    textareaRef.current?.blur();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (
      e.key === "Backspace" &&
      skillPrefix &&
      !editorContent &&
      !e.nativeEvent.isComposing
    ) {
      e.preventDefault();
      updateContent("");
      return;
    }
    // Handle Enter to submit
    if (
      e.key === "Enter" &&
      !e.shiftKey &&
      !isEditing &&
      !e.nativeEvent.isComposing
    ) {
      e.preventDefault();
      if (!isStreaming && !isDownloading) {
        handleSubmit();
      }
      return;
    }
  };

  const handleCompositionStart = () => {
    if (compositionEndTimeoutRef.current) {
      window.clearTimeout(compositionEndTimeoutRef.current);
    }
    setIsEditing(true);
  };

  const handleCompositionEnd = () => {
    // Add a small delay to handle the timing issue where Enter keydown
    // fires immediately after composition end
    compositionEndTimeoutRef.current = window.setTimeout(() => {
      setIsEditing(false);
    }, 10);
  };

  const handleCancel = () => {
    cancelMessage(chatId);
  };

  const handleCancelEdit = () => {
    onCancelEdit?.();

    // Focus the textarea after canceling edit mode
    setTimeout(() => {
      textareaRef.current?.focus();
    }, 0);
  };

  const updateContent = (content: string) => {
    setMessage((prev) => ({ ...prev, content }));
    if (!editingMessage) saveDraft(chatId, content);
  };

  const handleFileInputChange = async (
    e: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    const { validFiles, errors } = await processFiles(files, {
      selectedModel,
      hasVisionCapability,
    });
    handleFilesReceived(validFiles, errors);
  };

  const handleFilesUpload = async () => {
    if (!window.webview?.selectMultipleFiles) {
      fileInputRef.current?.click();
      return;
    }
    try {
      setFileUploadError(null);

      const results = await window.webview?.selectMultipleFiles();
      if (results && results.length > 0) {
        const files = results.filter((item) => item.dataURL).map(desktopFile);

        if (files.length > 0) {
          const { validFiles, errors } = await processFiles(files, {
            selectedModel,
            hasVisionCapability,
          });

          // Send processed files and errors to the same handler as FileUpload
          if (validFiles.length > 0 || errors.length > 0) {
            handleFilesReceived(validFiles, errors);
          }
        }
      }
    } catch (error) {
      console.error("Error selecting multiple files:", error);

      const errorEvent = new ErrorEvent({
        eventName: "error" as const,
        error:
          error instanceof Error ? error.message : "Failed to select files",
        code: "file_selection_error",
        details:
          "An error occurred while trying to open the file selection dialog. Please try again.",
      });

      setFileUploadError(errorEvent);
    } finally {
      focusChatFormInput();
    }
  };
  const projectControls = project && (
    <ProjectControls
      chatId={chatId}
      disabled={isStreaming || isDownloading}
      listingOnly={listingOnly}
      remote={remote}
      shared={shared}
      onReturn={focusChatFormInput}
    />
  );
  return (
    <div
      data-chat-form=""
      className={
        chatId === "new" ? "w-full max-w-[720px] mx-auto" : "px-5 pb-5"
      }
    >
      {chatId === "new" && (
        <div className="welcome-heading mb-7 text-center select-none">
          <Logo size={60} showBackground={false} containerClassName="mb-3" />
          <h2
            key={project ? "code" : "chat"}
            className="font-rounded text-[28px] font-semibold tracking-tight"
          >
            {project ? "What should we build?" : "How can I help?"}
          </h2>
        </div>
      )}

      {chatId !== "new" && projectControls}
      {confirmCloud && needsSharing && (
        <CloudReview
          model={modelName}
          project={project}
          skill={skill?.name}
          listingOnly={listingOnly}
          onCancel={() => setConfirmCloud(false)}
          onShare={submitMessage}
        />
      )}
      {shouldShowLoginBanner && (
        <DisplayLogin
          error={
            new ErrorEvent({
              eventName: "error",
              error:
                activeFeatureForBanner === "webSearch"
                  ? "Web search requires authentication"
                  : "Cloud models require authentication",
              code: "cloud_unauthorized",
            })
          }
          message={
            activeFeatureForBanner === "webSearch"
              ? "Web search requires an Ollama account"
              : "Cloud models require an Ollama account"
          }
          className="mb-4"
          onDismiss={() => {
            // Disable the active features when dismissing
            if (webSearchEnabled) setSettings({ WebSearchEnabled: false });
            setLoginPromptFeature(null);
          }}
        />
      )}

      {/* File upload error message */}
      {sendError && <ErrorMessage error={sendError} />}
      {preferences.error && (
        <p role="alert" className="mb-2 text-sm text-red-700 dark:text-red-300">
          {preferences.error.message}{" "}
          <button
            type="button"
            className="underline"
            onClick={preferences.retry}
          >
            Retry
          </button>
        </p>
      )}
      {fileUploadError && (
        <ErrorMessage
          error={fileUploadError}
          onDismiss={() => setFileUploadError(null)}
        />
      )}
      <div className="composer relative mx-auto flex w-full max-w-[768px] flex-col items-center rounded-[22px] border border-neutral-300 bg-white pt-4 pb-2.5 focus-within:border-neutral-400 dark:border-white/15 dark:bg-[#232426] dark:focus-within:border-white/30">
        {editingMessage && (
          <div className="w-full px-5 pb-2">
            <p className="text-xs text-neutral-500 dark:text-neutral-400">
              Editing this message replaces later replies.{" "}
              <button
                onClick={handleCancelEdit}
                className="font-medium underline"
              >
                Cancel
              </button>
            </p>
          </div>
        )}
        {(message.attachments.length > 0 || message.fileErrors.length > 0) && (
          <div className="attachment-list flex gap-2 overflow-x-auto px-3 pb-3 w-full">
            {message.attachments.map((attachment, index) => {
              const issue = unsupported(attachment.filename);
              return (
                <div
                  key={attachment.id}
                  className={`group flex items-center gap-2 py-2 px-3 rounded-lg transition-colors flex-shrink-0 ${
                    issue
                      ? "bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800"
                      : "bg-neutral-50 dark:bg-neutral-700/50 hover:bg-neutral-100 dark:hover:bg-neutral-700"
                  }`}
                >
                  {mediaType(attachment.filename) ? (
                    <MediaPreview
                      filename={attachment.filename}
                      data={attachment.data ?? attachment.originalData}
                      dataURL={attachmentURL(chatId, attachment.originalID)}
                      compact
                    />
                  ) : (
                    <svg
                      className="w-4 h-4 text-neutral-400 dark:text-neutral-500 flex-shrink-0"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={1.5}
                        d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                      />
                    </svg>
                  )}
                  <div className="flex flex-col min-w-0">
                    <span
                      title={attachment.filename}
                      className={`text-sm max-w-36 truncate ${issue ? "text-red-700 dark:text-red-300" : "text-neutral-700 dark:text-neutral-300"}`}
                    >
                      {attachment.filename}
                    </span>
                    {issue && (
                      <span className="text-xs text-red-600 dark:text-red-400 opacity-75">
                        {issue}
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => removeFile(index)}
                    className="opacity-80 hover:opacity-100 transition-opacity text-neutral-400 hover:text-neutral-600 dark:text-neutral-500 dark:hover:text-neutral-300 -mr-1 cursor-pointer"
                    aria-label={`Remove ${attachment.filename}`}
                  >
                    <svg
                      className="w-4 h-4"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M6 18L18 6M6 6l12 12"
                      />
                    </svg>
                  </button>
                </div>
              );
            })}
            {message.fileErrors.map((fileError, index) => (
              <div
                key={`error-${index}`}
                className="group flex items-center gap-2 py-2 px-3 rounded-lg bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 flex-shrink-0"
              >
                <svg
                  className="w-4 h-4 text-red-500 flex-shrink-0"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={1.5}
                    d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                  />
                </svg>
                <span className="text-sm text-red-700 dark:text-red-300 max-w-[100px] truncate">
                  {fileError.filename}
                </span>
                <span className="text-xs text-red-600 dark:text-red-400 opacity-75">
                  • {fileError.error}
                </span>
                <button
                  type="button"
                  onClick={() => removeFileError(index)}
                  className="opacity-80 hover:opacity-100 transition-opacity text-red-400 hover:text-red-600 dark:text-red-500 dark:hover:text-red-300 -mr-1 ml-auto"
                  aria-label={`Remove ${fileError.filename}`}
                >
                  <svg
                    className="w-4 h-4"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M6 18L18 6M6 6l12 12"
                    />
                  </svg>
                </button>
              </div>
            ))}
          </div>
        )}

        {skill && skillPrefix && (
          <div className="skill-tag mb-2 w-full px-5 text-xs text-blue-600 dark:text-blue-400">
            <button
              type="button"
              className="max-w-full truncate rounded-lg bg-blue-500/10 px-2 py-1"
              title="Remove skill"
              aria-label={`Remove /${skill.name}`}
              onClick={() => {
                updateContent(editorContent);
                focusChatFormInput();
              }}
            >
              {skill.name} ×
            </button>
          </div>
        )}
        <div className="relative w-full px-5">
          <textarea
            ref={textareaRef}
            value={editorContent}
            onChange={(event) =>
              updateContent(skillPrefix + event.target.value)
            }
            aria-label="Message"
            autoCorrect={project || prefix !== undefined ? "off" : undefined}
            autoCapitalize={project || prefix !== undefined ? "off" : undefined}
            spellCheck={project || prefix !== undefined ? false : undefined}
            placeholder={
              isDisabled
                ? "Connecting to Ollama…"
                : project
                  ? "Describe a change or ask about the project"
                  : chatId === "new"
                    ? "Ask anything"
                    : "Message Ollama"
            }
            disabled={isDisabled}
            readOnly={chatId === "new" && isStreaming}
            className="allow-context-menu block w-full resize-none overflow-y-auto bg-transparent leading-6 outline-none placeholder:text-neutral-500 dark:placeholder:text-neutral-400"
            rows={chatId === "new" ? 2 : 1}
            onKeyDown={handleKeyDown}
            onCompositionStart={handleCompositionStart}
            onCompositionEnd={handleCompositionEnd}
          />
        </div>

        {/* Controls */}
        <div className="composer-row flex w-full items-center justify-end gap-1 px-3 pt-3">
          {!isDisabled && (
            <div className="mr-auto flex shrink-0 items-center gap-2">
              <div className="composer-tools flex gap-1">
                {/* File Upload Buttons */}
                <button
                  type="button"
                  onClick={handleFilesUpload}
                  className="icon-button"
                  aria-label="Attach files"
                  title={[
                    "Attach documents",
                    hasVisionCapability && "images",
                    hasAudio && "WAV, M4A or MP3 audio",
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                >
                  <PaperClipIcon className="size-5 stroke-[1.7]" />
                </button>
                <SkillPicker
                  active={skill?.name}
                  remote={remote}
                  prefix={prefix}
                  composer={textareaRef}
                  onPick={(name) => {
                    updateContent(
                      selectSkill(message.content, name, skill?.name),
                    );
                    focusChatFormInput();
                  }}
                />
                {reasoningControl && (
                  <ThinkButton key={modelName} control={reasoningControl} />
                )}
                <WebSearchButton
                  isVisible={
                    !project &&
                    !projectHistory &&
                    !skill &&
                    hasTools &&
                    cloudDisabled === false
                  }
                  isActive={webSearchEnabled}
                  onToggle={() => {
                    if (!webSearchEnabled && !isAuthenticated) {
                      setLoginPromptFeature("webSearch");
                    }
                    const enable = !webSearchEnabled;
                    if (exclusiveTools && enable && level === true) {
                      preferences.update({ think: false });
                    }
                    setSettings({ WebSearchEnabled: enable });
                  }}
                />
              </div>
            </div>
          )}

          {/* Model picker and submit button */}
          <div className="composer-selection relative flex min-w-0 max-w-full items-center gap-1.5">
            <ContextMeter
              key={modelName}
              preferences={preferences}
              reasoning={reasoningControl}
              chatId={chatId}
              history={history}
              editIndex={editingMessage?.index}
              draft={message}
              skillBytes={skill?.bytes}
              project={project}
              vision={hasVisionCapability}
              model={modelName}
              remote={remote}
              details={details}
              configured={settingsData?.ContextLength}
              recommended={recommendation?.context_length}
            />
            <ModelPicker
              chatId={chatId}
              contextLength={preferences.values.contextLength}
              onModelSelect={focusChatFormInput}
              onEscape={focusChatFormInput}
              isDisabled={isDisabled || isStreaming}
            />
            <button
              type="button"
              title={
                isStreaming || isDownloading
                  ? "Stop"
                  : project && !project.id
                    ? "Choose a folder first"
                    : needsReview
                      ? "Review before sending to Cloud"
                      : "Send message"
              }
              aria-haspopup={
                needsReview && !isStreaming && !isDownloading
                  ? "dialog"
                  : undefined
              }
              onClick={
                isStreaming || isDownloading ? handleCancel : handleSubmit
              }
              disabled={!isStreaming && !isDownloading && !canSend}
              className={`send-message flex items-center justify-center size-9 shrink-0 rounded-full bg-blue-600 text-white hover:bg-blue-700 disabled:bg-neutral-200 disabled:text-neutral-500 dark:disabled:bg-white/10 dark:disabled:text-neutral-400 focus:outline-none focus:ring-2 focus:ring-blue-500`}
            >
              {isStreaming || isDownloading ? (
                <svg
                  className="h-3 w-3 fill-current"
                  viewBox="0 0 15 15"
                  fill="none"
                  xmlns="http://www.w3.org/2000/svg"
                >
                  <path d="M0 12.3838C0 13.6055 0.738281 14.3262 1.96875 14.3262H12.3486C13.5879 14.3262 14.3174 13.6055 14.3174 12.3838V1.94238C14.3174 0.720703 13.5879 0 12.3486 0H1.96875C0.738281 0 0 0.720703 0 1.94238V12.3838Z" />
                </svg>
              ) : (
                <svg
                  className="h-3.5 w-3.5 fill-current"
                  viewBox="0 0 14 17"
                  fill="none"
                  xmlns="http://www.w3.org/2000/svg"
                >
                  <path d="M0.918802 7.73542C1.19144 7.73542 1.43401 7.63188 1.60065 7.45804L3.59348 5.48929L6.7957 1.89614L10.0107 5.48929L12.0067 7.45804C12.179 7.63188 12.416 7.73542 12.6886 7.73542C13.2182 7.73542 13.6074 7.33974 13.6074 6.80466C13.6074 6.54785 13.5149 6.3174 13.3131 6.10998L7.51833 0.306385C7.32603 0.106874 7.06851 0 6.8029 0C6.5373 0 6.2782 0.106874 6.08748 0.306385L0.299881 6.10998C0.0996671 6.3174 0 6.54785 0 6.80466C0 7.33974 0.389177 7.73542 0.918802 7.73542ZM6.8029 16.6848C7.36909 16.6848 7.76073 16.2909 7.76073 15.7136V4.79494L7.65544 1.93059C7.65544 1.40993 7.31091 1.06066 6.8029 1.06066C6.29332 1.06066 5.94879 1.40993 5.94879 1.93059L5.8435 4.79494V15.7136C5.8435 16.2909 6.23672 16.6848 6.8029 16.6848Z" />
                </svg>
              )}
            </button>
          </div>
        </div>
      </div>

      {chatId === "new" && projectControls}
      {chatId === "new" && (
        <RecentChats
          key={project ? "code" : "chat"}
          codeMode={!!project}
          listingOnly={listingOnly}
          vision={hasVisionCapability}
          audio={hasAudio}
          onPrompt={(text) => {
            updateContent(skillPrefix + text + editorContent);
            textareaRef.current?.focus();
          }}
        />
      )}
      {/* Hidden file input for fallback */}
      <input
        ref={fileInputRef}
        type="file"
        accept="*/*"
        multiple
        onChange={handleFileInputChange}
        className="hidden"
      />
    </div>
  );
}

export default ChatForm;
