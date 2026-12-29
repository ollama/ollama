import { createFileRoute, lazyRouteComponent } from "@tanstack/react-router";
import { studioSearch } from "@/lib/studio";

export const Route = createFileRoute("/studio")({
  validateSearch: studioSearch,
  component: lazyRouteComponent(
    () => import("@/components/studio/StudioScreen"),
    "StudioScreen",
  ),
});
