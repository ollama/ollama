import { useEffect, useLayoutEffect, useRef } from "react";
import { CloudAsk, DownloadAsk } from "./Ask";
import { Thread } from "./Blocks";
import { Composer } from "./Composer";
import { windows } from "./bridge";
import { changed, glide, lift } from "./motion";
import { Hello } from "./Start";
import { blank, landed, useStore } from "./store";
import { Icon, Veils } from "./ui";

// Chat is the chat column: the chat scrolls under the llama and the
// message box, which floats over its foot.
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
  // Until something's said, the message box is in the middle, under hello,
  // or in an incognito chat, what that means.
  const quiet = useStore(blank);
  const scroller = useRef<HTMLDivElement>(null);
  const pad = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLFormElement>(null);
  const follow = useRef({ on: true, top: 0 });
  const incognito = !!open?.chat.incognito;

  // stick keeps the chat at its bottom while it follows, and moves it only
  // when there's more below. Setting where it's scrolled, even to where it
  // is, stops the Mac's bounce at the bottom, and a reply changes the chat
  // many times a second, its hidden thinking too.
  // Nor does it move while a message is being changed.
  const editing = useRef(false);
  editing.current = useStore((s) => !!s.editing);
  const stick = () => {
    const el = scroller.current;
    if (!el || editing.current) return;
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

  // A message the person sends lifts out of the message box, and what's
  // above it moves up to make room. One that's changed goes from where it was.
  const said = open?.blocks.findLast((b) => b.kind === "user");
  const before = useRef({ chat: "", said: "", top: 0 });
  useLayoutEffect(() => {
    const thread = content.current?.querySelector<HTMLElement>("[data-thread]");
    const b = before.current;
    const top = thread?.getBoundingClientRect().top ?? 0;
    const message =
      said &&
      thread?.querySelector<HTMLElement>(`[data-block="${said.id}"] > *`);
    if (thread && message && b.chat === open?.chat.id) {
      if (said.time! >= changed.at) {
        editing.current = false;
        stick();
        glide(thread, message);
      } else if (
        b.said !== said.id &&
        follow.current.on &&
        !landed.has(`${open.chat.id}:${said.id}`)
      ) {
        lift(thread, message, b.top - top);
      }
    }
    before.current = { chat: open?.chat.id ?? "", said: said?.id ?? "", top };
  });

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
        className="edges beside absolute inset-0 overflow-y-auto [scrollbar-gutter:stable_both-edges]"
      >
        {!incognito && <Veils />}
        {/* A pixel taller than the view, so a short chat bounces too. */}
        <div
          ref={content}
          data-find
          data-beside
          className={`mx-auto flex min-h-[calc(100%+1px)] max-w-[760px] flex-col gap-4 px-6 ${incognito ? "pt-10" : "pt-[calc(var(--bar)+28px)]"}`}
        >
          {open && open.blocks.length > 0 && (
            <div key={`thread:${open.chat.id}`} data-thread>
              <Thread
                chat={open.chat}
                blocks={open.blocks}
                queued={open.queued}
              />
            </div>
          )}
          <CloudAsk />
          <DownloadAsk />
          <div ref={pad} className="shrink-0" />
        </div>
      </div>
      <Composer
        ref={composer}
        scroller={scroller}
        centered={quiet}
        intro={quiet && (incognito ? <IncognitoIntro /> : <Hello />)}
        outro={quiet && incognito && <IncognitoNote />}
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
      Incognito chats aren't saved on this {computer} or listed with the others.
      They're gone when you leave or quit.
    </p>
  );
}
