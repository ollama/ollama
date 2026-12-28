import { MessageDetails } from "./MessageDetails";
import StreamingMarkdownContent from "./StreamingMarkdownContent";

export default function Thinking({
  thinking,
  startTime,
  endTime,
  streaming,
}: {
  thinking: string;
  startTime?: Date;
  endTime?: Date;
  streaming: boolean;
}) {
  const active = streaming && !endTime;
  const seconds =
    startTime && endTime
      ? (endTime.getTime() - startTime.getTime()) / 1000
      : undefined;
  const label = active
    ? "Thinking…"
    : seconds === undefined || !Number.isFinite(seconds)
      ? "Reasoning"
      : seconds < 2
        ? "Thought for a moment"
        : `Thought for ${seconds.toFixed(1)} seconds`;

  return (
    <div className="mb-2">
      <MessageDetails label={label}>
        <StreamingMarkdownContent
          content={thinking}
          isStreaming={active}
          size="sm"
        />
      </MessageDetails>
    </div>
  );
}
