import { useEffect, useLayoutEffect, useRef } from "react";
import { CloudAsk } from "./Ask";
import { Thread } from "./Blocks";
import { Composer } from "./Composer";
import { windows } from "./bridge";
import { useStore } from "./store";
import { Icon } from "./ui";
import { Welcome } from "./Welcome";

// Chat is the chat column: the chat scrolls under the
// window's top and the message box, which floats over its foot, and fades
// in under both.
//
// The chat follows its newest message while the person is at its bottom.
// Scrolling up stops it, so what they're reading stays put while a reply
// streams in below; scrolling back down to the bottom starts it again. A
// chat opened, a message sent, or a question asked, starts at the bottom.
// The chat stays as it was while another page shows, where it was
// scrolled to included.
export function Chat() {
  const open = useStore((s) => s.open);
  const ask = useStore((s) => s.ask);
  const scroller = useRef<HTMLDivElement>(null);
  const pad = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLFormElement>(null);
  const follow = useRef({ on: true, top: 0 });
  const working = open?.chat.status === "working";
  // Ollama greets the person in the main chat. A side chat or an
  // incognito one has no greeting: until something's said, it says what it
  // is, with the message box in the middle.
  const main = useStore((s) => s.app?.main);
  const incognito = !!open?.chat.incognito;
  const side = !!open && open.chat.id !== main && !incognito;
  const quiet = (incognito || side) && !open?.blocks.length && !ask;

  // stick keeps the chat at its bottom while it follows, and moves it only
  // when there's more below. Setting where it's scrolled, even to where it
  // is, stops the Mac's bounce at the bottom, and a reply changes the chat
  // many times a second, its hidden thinking too.
  const stick = () => {
    const el = scroller.current;
    if (!el) return;
    const bottom = el.scrollHeight - el.clientHeight;
    if (follow.current.on && el.scrollTop < bottom - 1) el.scrollTop = bottom;
    follow.current.top = el.scrollTop;
  };

  // Back from another page, the chat is where it was. Effects start again
  // then, so a new chat or question is told by what the chat last showed.
  const was = useRef({ chat: open?.chat.id, ask });
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && !follow.current.on) el.scrollTop = follow.current.top;
  }, []);
  useLayoutEffect(() => {
    const w = was.current;
    if (w.chat !== open?.chat.id || w.ask !== ask) follow.current.on = true;
    was.current = { chat: open?.chat.id, ask };
  });
  useLayoutEffect(stick);

  // The room under the last message is the message box's height, which
  // grows with what's typed. The chat follows a reply as it shows, which
  // it does at its own pace, between the store's changes.
  useEffect(() => {
    const box = composer.current;
    if (!box) return;
    const fit = new ResizeObserver(() => {
      // A chat with nothing to scroll shows no scroll bar, though it's a
      // pixel taller than the view, so it bounces.
      const el = scroller.current;
      el?.toggleAttribute("data-short", el.scrollHeight - el.clientHeight <= 1);
      // Room for the last reply's model and time, which take none of
      // their own, and some air above the box.
      if (pad.current) pad.current.style.height = box.offsetHeight + 36 + "px";
      const pill = box.querySelector<HTMLElement>("[data-pill]");
      if (pill && scroller.current) {
        const cut = box.offsetHeight - pill.offsetTop - pill.offsetHeight / 2;
        scroller.current.style.setProperty("--cut", cut + "px");
      }
      stick();
    });
    fit.observe(box);
    if (content.current) fit.observe(content.current);
    if (scroller.current) fit.observe(scroller.current);
    return () => fit.disconnect();
  }, []);

  return (
    <div className="relative min-w-0 flex-1">
      <div
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          const f = follow.current;
          if (!el.clientHeight) return;
          if (el.scrollHeight - el.scrollTop - el.clientHeight < 4) f.on = true;
          else if (el.scrollTop < f.top) f.on = false;
          f.top = el.scrollTop;
        }}
        // A wheel or trackpad stops following as it starts to scroll up,
        // before the chat moves.
        onWheel={(e) => {
          if (e.deltaY < 0) follow.current.on = false;
        }}
        className={`fade-edges absolute inset-0 overflow-y-auto [scrollbar-gutter:stable_both-edges] ${incognito ? "[--fade-from:0px] [--fade-to:24px]" : ""}`}
      >
        {/* A pixel taller than the view, so a short chat bounces too. */}
        <div
          ref={content}
          data-find
          className={`mx-auto flex min-h-[calc(100%+1px)] max-w-[760px] flex-col gap-4 px-6 ${incognito ? "pt-10" : "pt-[102px] win:pt-16"}`}
        >
          {open && open.chat.id === main && (
            <Welcome
              key={`welcome:${open.chat.id}`}
              chat={open.chat}
              first={open.blocks.find((b) => b.kind === "user")?.text}
            />
          )}
          {open && open.blocks.length > 0 && (
            <Thread
              key={`thread:${open.chat.id}`}
              chat={open.chat}
              blocks={open.blocks}
              working={working}
            />
          )}
          <CloudAsk />
          <div ref={pad} className="shrink-0" />
        </div>
      </div>
      <Composer
        ref={composer}
        scroller={scroller}
        centered={quiet}
        intro={quiet && (incognito ? <IncognitoIntro /> : <SideIntro />)}
        outro={quiet && (incognito ? <IncognitoNote /> : <SideNote />)}
        onSend={() => {
          follow.current.on = true;
          stick();
        }}
      />
    </div>
  );
}

const computer = windows ? "PC" : "Mac";

function IncognitoIntro() {
  return (
    <div className="mb-6 flex animate-fade items-center gap-2.5 text-ink">
      <Icon name="ghost" size={22} />
      <h1 className="m-0 text-[26px] font-semibold tracking-[-0.4px]">
        You're incognito
      </h1>
    </div>
  );
}

function IncognitoNote() {
  return (
    <p className="m-0 mt-5 max-w-[360px] animate-fade text-center text-[13px] leading-[1.5] text-muted">
      Incognito chats aren't saved on this {computer} or listed with your chats.
      They're gone when you leave or quit.
    </p>
  );
}

function SideIntro() {
  return (
    <h1 className="m-0 mb-6 animate-fade text-[26px] font-semibold tracking-[-0.4px] text-ink">
      New side chat
    </h1>
  );
}

function SideNote() {
  return (
    <p className="m-0 mt-5 max-w-[360px] animate-fade text-center text-[13px] leading-[1.5] text-muted">
      A side chat keeps a topic apart from your main chat.
    </p>
  );
}
