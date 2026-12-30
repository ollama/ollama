import { useState, type ReactNode } from "react";
import { useStore } from "./store";

// late is when it says something gentler.
const late = () => new Date().getHours() >= 23 || new Date().getHours() < 5;

// Hello is what a new chat says over the message box. It makes way for the
// commands.
export function Hello({ children }: { children: ReactNode }) {
  return (
    <div className="absolute inset-x-6 bottom-full mb-5 cursor-default text-center in-[:has(>[role=listbox])]:hidden">
      {children}
    </div>
  );
}

// lines are what a new chat says, by day and late at night.
const lines = {
  day: [
    "What's on your mind?",
    "Where should we start?",
    "What are you curious about?",
    "What's next?",
  ],
  night: ["Late-night thoughts?", "One more thing?", "Nice and quiet."],
};

// line is the next of them for each new chat, which keeps it.
let turn = Math.floor(Math.random() * 12);
let last = "";
function line(chat: string, night: boolean) {
  if (last && chat !== last) turn++;
  last = chat;
  const these = night ? lines.night : lines.day;
  return these[turn % these.length];
}

export function Greeting({ incognito }: { incognito?: boolean }) {
  const [night] = useState(late);
  const chat = useStore((s) => s.open?.chat.id ?? "");
  return (
    <h1 className="m-0 text-[20px]/7 font-semibold">
      {incognito ? "You're incognito." : line(chat, night)}
    </h1>
  );
}

// IncognitoNote is well below the message box, which stays where it is in any
// new chat.
export function IncognitoNote() {
  return (
    <p className="absolute inset-x-6 top-full m-0 mt-8 text-center text-[13px]/5 text-muted">
      This chat won't be saved.
    </p>
  );
}
