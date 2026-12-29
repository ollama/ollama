import type { Model } from "@/gotypes";
import { Link } from "@/components/ui/link";
import { toolsFor, type StudioTask } from "@/lib/studio";

export function StudioLink({
  model,
  preferred,
}: {
  model: Model;
  preferred?: StudioTask;
}) {
  const tools = toolsFor(model);
  const task = preferred && tools.includes(preferred) ? preferred : tools[0];
  return task ? (
    <Link
      to="/studio"
      search={{ model: model.model, task }}
      className="model-button"
      aria-label={"Open " + model.model + " in Studio"}
    >
      Studio
    </Link>
  ) : null;
}
