import { studioSearch } from "@/lib/studio";
import { createFileRoute } from "@tanstack/react-router";
import { AppLayout } from "@/components/AppSidebar";
import { ModelsScreen } from "@/components/models/ModelsScreen";

export const Route = createFileRoute("/models")({
  validateSearch: studioSearch,
  component: ModelsRoute,
});

function ModelsRoute() {
  const { task } = Route.useSearch();
  return (
    <AppLayout current="models">
      <ModelsScreen key={task} task={task} />
    </AppLayout>
  );
}
