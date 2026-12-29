import { useLayoutEffect, useRef, useState } from "react";
import { useNavigate, useSearch } from "@tanstack/react-router";
import { studioIcons } from "./icons";
import { ArrowUpRightIcon } from "@heroicons/react/24/outline";
import { useInstalledModels } from "@/hooks/useModels";
import { useSettings } from "@/hooks/useSettings";
import { Link } from "@/components/ui/link";
import { ModelNotice } from "@/components/models/Controls";
import {
  draftForModel,
  studioTasks,
  studioChoices,
  taskNames,
  toolsFor,
  type StudioTask,
} from "@/lib/studio";
import { AppLayout } from "@/components/AppSidebar";
import { StudioTool } from "./StudioTool";
import type { StudioDraft } from "@/lib/studio";

export function StudioScreen() {
  // Keep the five workspaces in memory only while Studio is open.
  const [drafts, setDrafts] = useState<
    Partial<Record<StudioTask, StudioDraft>>
  >({});
  const scroll = useRef<HTMLDivElement>(null);
  const route = useSearch({ from: "/studio" });
  const navigate = useNavigate();
  const inventory = useInstalledModels();
  const models = inventory.data ?? [];
  const { settings } = useSettings();
  const preferred = models.find(
    (item) => item.model === (route.model || settings.selectedModel),
  );
  const task =
    route.task ??
    (preferred && toolsFor(preferred)[0]) ??
    taskNames.find((key) =>
      models.some((item) => toolsFor(item).includes(key)),
    ) ??
    "vision";
  const tool = studioTasks[task];
  const choices = studioChoices(models, task);
  const draft = drafts[task];
  const model =
    choices.find((item) => item.model === (route.model || draft?.model)) ??
    choices.find((item) => item === preferred) ??
    choices[0];
  useLayoutEffect(() => {
    scroll.current?.scrollTo(0, 0);
  }, [task]);
  return (
    <AppLayout current="studio">
      <div ref={scroll} className="model-library">
        <div className="library-body studio-body">
          <nav className="studio-tabs" aria-label="Studio tools">
            {taskNames.map((key) => {
              const Icon = studioIcons[key];
              return (
                <button
                  key={key}
                  aria-pressed={key === task}
                  onClick={() => {
                    if (task === key) return;
                    if (model) {
                      setDrafts((prev) => ({
                        ...prev,
                        [task]: draftForModel(task, model, prev[task]),
                      }));
                    }
                    void navigate({
                      to: "/studio",
                      search: { task: key, model: drafts[key]?.model },
                    });
                  }}
                >
                  <Icon className="size-[17px] shrink-0" />
                  {studioTasks[key].name}
                </button>
              );
            })}
          </nav>
          <section className="model-results" key={task}>
            <header className="mb-5">
              <h2 className="font-semibold tracking-tight text-[22px]">
                {tool.title}
              </h2>
              <p className="mt-1 text-sm leading-5 model-muted">{tool.hint}</p>
            </header>
            {inventory.isLoading ? (
              <ModelNotice message="Reading installed models…" />
            ) : inventory.isError ? (
              <ModelNotice
                message="Couldn’t load your local models."
                retry={() => void inventory.refetch()}
              />
            ) : model ? (
              <StudioTool
                model={model}
                choices={choices}
                task={task}
                draft={draft}
                onSelect={(name) =>
                  void navigate({
                    to: "/studio",
                    search: { task, model: name },
                    replace: true,
                  })
                }
                onChange={(value) =>
                  setDrafts((prev) => ({ ...prev, [task]: value }))
                }
              />
            ) : (
              <NoModel task={task} />
            )}
          </section>
        </div>
      </div>
    </AppLayout>
  );
}

function NoModel({ task }: { task: StudioTask }) {
  const Icon = studioIcons[task];
  const details = {
    vision: "Choose a local vision model to work with PNG, JPEG or WebP files.",
    audio: "Choose a model with audio input, such as Gemma 4 E2B.",
    speech: "Choose a speech model such as Phonon to generate WAV files.",
    compare: "Choose an embedding model to compare text, images or audio.",
    decision: "Choose a decision model to classify inputs and see the scores.",
  };
  return (
    <div className="studio-empty">
      <Icon className="size-8 mb-4 stroke-[1.4] model-muted" />
      <h3 className="font-medium">No compatible local model</h3>
      <p className="mt-1 mb-4 text-sm model-muted max-w-sm">{details[task]}</p>
      <Link
        to="/models"
        search={{ task }}
        className="model-button"
        data-primary=""
      >
        Find models
        <ArrowUpRightIcon className="size-4" />
      </Link>
    </div>
  );
}
