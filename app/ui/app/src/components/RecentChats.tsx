import { useContext } from "react";
import { Link } from "@/components/ui/link";
import {
  ArrowUpRightIcon,
  ChatBubbleLeftIcon,
  StarIcon,
  BugAntIcon,
  FolderOpenIcon,
  BeakerIcon,
  CodeBracketIcon,
  PhotoIcon,
  SpeakerWaveIcon,
  PencilSquareIcon,
  ListBulletIcon,
} from "@heroicons/react/24/outline";
import { useChats } from "@/hooks/useChats";
import {
  chatDate,
  chatTitle,
  chatExcerpt,
  OpenChatSearch,
} from "@/lib/chatHistory";
import { readDraft } from "@/lib/chatSession";

const starters = [
  {
    icon: PencilSquareIcon,
    label: "Draft an email",
    prompt: "Help me write an email about ",
  },
  {
    icon: CodeBracketIcon,
    label: "Explain code",
    prompt: "Explain this code step by step and flag any potential issues.\n\n",
  },
  {
    icon: ListBulletIcon,
    label: "Summarize notes",
    prompt: "Summarize these notes and list the next steps.\n\n",
  },
];

const codeStarters = [
  {
    icon: FolderOpenIcon,
    label: "Explore project",
    prompt:
      "List the project files, identify the entry points and explain how the pieces fit together. ",
  },
  {
    icon: BugAntIcon,
    label: "Review code",
    prompt:
      "Review this project for bugs. Read relevant files and cite specific examples. ",
  },
  {
    icon: BeakerIcon,
    label: "Plan tests",
    prompt:
      "Read the project to identify important cases that are missing tests. ",
  },
];
export function RecentChats({
  onPrompt,
  codeMode,
  listingOnly,
  vision,
  audio,
}: {
  onPrompt: (text: string) => void;
  codeMode: boolean;
  listingOnly: boolean;
  vision: boolean;
  audio: boolean;
}) {
  const { data } = useChats();
  const openSearch = useContext(OpenChatSearch);
  if (!data && !codeMode) return null;
  if (codeMode || !data?.chatInfos?.length) {
    const prompts = codeMode
      ? listingOnly
        ? [
            {
              icon: FolderOpenIcon,
              label: "List folder",
              prompt:
                "Describe the visible files and folders at the project root.",
            },
          ]
        : codeStarters
      : [
          ...(vision
            ? [
                {
                  icon: PhotoIcon,
                  label: "Analyze image",
                  prompt:
                    "Describe what is in the attached image and highlight important details. ",
                },
              ]
            : []),
          ...(audio
            ? [
                {
                  icon: SpeakerWaveIcon,
                  label: "Transcribe audio",
                  prompt:
                    "Transcribe the attached WAV recording in its original language. ",
                },
              ]
            : []),
          ...starters,
        ].slice(0, 3);
    return (
      <div className="prompt-suggestions mt-4 flex flex-wrap justify-center gap-2 text-[13px] text-neutral-600 dark:text-neutral-300">
        {prompts.map(({ icon: Icon, label, prompt }) => (
          <button
            key={label}
            className="flex items-center gap-2 rounded-lg px-3 py-2 bg-neutral-500/5 hover:bg-neutral-500/10 dark:hover:bg-white/10"
            onClick={() => onPrompt(prompt)}
          >
            <Icon className="size-4" />
            {label}
          </button>
        ))}
      </div>
    );
  }
  return (
    <section className="recent-chats mx-auto mt-8 w-full max-w-[680px] select-none">
      <div className="mb-1.5 flex items-center justify-between px-3 text-[13px] font-medium">
        <h2 className="text-neutral-600 dark:text-neutral-300">
          Continue a chat
        </h2>
        <button
          onClick={openSearch}
          className="py-1 text-neutral-500 hover:text-blue-600 dark:text-neutral-400 dark:hover:text-blue-400"
        >
          View all
        </button>
      </div>
      {data.chatInfos.slice(0, 3).map((chat) => {
        const draft = readDraft(chat.id);
        const excerpt = chatExcerpt(chat);
        const Icon = chat.favorite ? StarIcon : ChatBubbleLeftIcon;
        return (
          <Link
            key={chat.id}
            to="/c/$chatId"
            params={{ chatId: chat.id }}
            draggable={false}
            className="group flex items-center gap-3 rounded-xl px-3 py-2.5 hover:bg-neutral-100 dark:hover:bg-white/5"
          >
            <Icon
              className={`size-[17px] shrink-0 ${chat.favorite ? "fill-amber-400 text-amber-500" : "text-neutral-500 dark:text-neutral-400"}`}
            />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">
                {chatTitle(chat)}
              </span>
              {(draft || excerpt) && (
                <span className="block truncate text-[13px] text-neutral-500 dark:text-neutral-400">
                  {draft ? (
                    <>
                      <span className="mr-2 text-blue-600 dark:text-blue-400">
                        Draft
                      </span>
                      {draft}
                    </>
                  ) : (
                    excerpt
                  )}
                </span>
              )}
            </span>
            <span className="text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
              {chatDate(chat.updatedAt)}
            </span>
            <ArrowUpRightIcon className="size-4 shrink-0 text-neutral-400 group-hover:text-current" />
          </Link>
        );
      })}
    </section>
  );
}
