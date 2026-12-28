import { AppLayout } from "@/components/AppSidebar";
import { createFileRoute } from "@tanstack/react-router";
import Settings from "@/components/Settings";

export const Route = createFileRoute("/settings")({
  component: SettingsRoute,
});

function SettingsRoute() {
  return (
    <AppLayout current="settings">
      <Settings />
    </AppLayout>
  );
}
