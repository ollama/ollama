import { Mark } from "./ui";

// What a new chat shows above the message box: Ollama, blinking now and then.
export function Hello() {
  return (
    <div className="mb-14 flex justify-center">
      <Mark size={64} alive />
    </div>
  );
}
