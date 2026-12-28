import { AppLayout } from "@/components/AppSidebar";
import { ConnectAppsScreen } from "@/components/Onboarding";
import { createFileRoute } from "@tanstack/react-router";

export const Route = createFileRoute("/connect")({
  component: ConnectRoute,
});

function ConnectRoute() {
  return (
    <AppLayout current="apps">
      <ConnectAppsScreen />
    </AppLayout>
  );
}
