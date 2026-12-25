import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  type MouseEvent,
} from "react";
import { CloudAsk, DownloadAsk } from "./Ask";
import { Thread } from "./Blocks";
import { Composer } from "./Composer";
import { computer } from "./bridge";
import { changed, glide, glideDown, held, lift, lowest, still } from "./motion";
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
  // content is the chat with room for the message box, and inner without.
  const content = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLFormElement>(null);
  const follow = useRef({
    on: true,
    top: 0,
    // tall is how much room the chat has, foot how much is under it, line how
    // tall what's typed is, and wide how wide the chat is, since when.
    tall: 0,
    foot: 0,
    line: 0,
    wide: 0,
    since: 0,
    // sent is set from when a message is sent until it's in the chat, and
    // frame while the chat glides.
    sent: false,
    frame: 0,
  });
  // A model updated from the chat is a line in it, after what was said by
  // then, and goes if that does.
  const update = useStore((s) => s.updates[s.open?.chat.id ?? ""]);
  const blocks = useMemo(() => {
    const all = open?.blocks ?? [];
    if (!update) return all;
    const { model, after } = update;
    const at = after ? all.findIndex((b) => b.id === after.id) + 1 : 0;
    if (after && !at) return all;
    const id = "update:" + model;
    const line = { id, kind: "update" as const, model, time: after?.time };
    return [...all.slice(0, at), line, ...all.slice(at)];
  }, [open?.blocks, update]);
  const incognito = !!open?.chat.incognito;
  const working = open?.chat.status === "working";

  // stick keeps the chat at its bottom while it follows, and moves it only
  // when there's more below. Setting where it's scrolled, even to where it
  // is, stops the Mac's bounce at the bottom, and a reply changes the chat
  // many times a second, its hidden thinking too.
  // Nor does it move while a message is being changed.
  //
  // As a reply goes from one thing to the next, what's at its foot goes before
  // the next comes. Its room stays until that fills it, so nothing drops only
  // to rise again, and the chat glides to what's new rather than jump.
  const editing = useRef(false);
  editing.current = useStore((s) => !!s.editing);
  const stick = (fresh = false) => {
    const el = scroller.current;
    const all = content.current;
    const has = inner.current;
    const box = composer.current;
    if (!el || !all || !has || !box) return;
    const f = follow.current;
    // Room for the last reply's model and time, which take none of their own,
    // and some air above the box.
    const foot = box.offsetHeight + 64;
    const line = box.querySelector("textarea")!.offsetHeight;
    const typed = line > f.line;
    const tall = has.offsetTop + has.offsetHeight;
    // What's in it takes a moment to fit a new width.
    if (has.offsetWidth !== f.wide) f.since = performance.now();
    if (performance.now() - f.since < 100 || editing.current) fresh = true;
    if (fresh) f.sent = false;
    // So does the room the box had, for the message that left it.
    if (f.sent || line === f.line) f.tall += Math.max(0, f.foot - foot);
    // Room they've scrolled up past goes.
    const seen = f.top + el.clientHeight - foot;
    f.tall = fresh ? tall : Math.max(tall, Math.min(f.tall, seen));
    f.foot = foot;
    f.line = line;
    f.wide = has.offsetWidth;
    // It's the least the chat is tall, so as something goes, it isn't shorter
    // for even a moment, which would stop the bounce too.
    all.style.minHeight = `max(100% + 1px, ${foot + f.tall}px)`;
    const bottom = lowest(el, all);
    // Past the top, it's bouncing.
    const at = el.scrollTop;
    if (f.on && !editing.current && at >= 0 && at < bottom - 1) {
      if (!fresh && !typed && !still()) {
        f.frame ||= glideDown(el, all, f);
        return;
      }
      cancelAnimationFrame(f.frame);
      f.frame = 0;
      el.scrollTop = bottom;
    }
    f.top = el.scrollTop;
  };

  // Back from another page, the chat is where it was. Effects start again
  // then, so a new chat or question is told by what the chat last showed.
  const thinking = useStore((s) => s.thinking);
  const was = useRef<{
    chat?: string;
    ask: typeof ask;
    update: typeof update;
    said?: string;
    thinking: boolean;
  }>({
    chat: open?.chat.id,
    ask,
    update,
    thinking,
  });
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && !follow.current.on) el.scrollTop = follow.current.top;
  }, []);
  const said = open?.blocks.findLast((b) => b.kind === "user");
  useLayoutEffect(() => {
    const w = was.current;
    const now = { chat: open?.chat.id, ask, update, said: said?.id, thinking };
    const fresh = w.chat !== now.chat || w.ask !== ask;
    if (fresh || w.update !== update) follow.current.on = true;
    was.current = now;
    const flipped = w.thinking !== thinking;
    if (flipped && !follow.current.on && held.line?.isConnected)
      scroller.current!.scrollTop +=
        held.line.getBoundingClientRect().top - held.top;
    stick(fresh || flipped || w.said !== now.said);
  });

  // A message the person sends lifts out of the message box, and what's
  // above it moves up to make room. One that's changed goes from where it was.
  const before = useRef({ chat: "", said: "", top: 0 });
  const mark = () => {
    const thread = content.current?.querySelector("[data-thread]");
    if (thread) before.current.top = thread.getBoundingClientRect().top;
  };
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
        stick(true);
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
      const pill = box.querySelector<HTMLElement>("[data-pill]");
      if (pill && scroller.current) {
        const cut = box.offsetHeight - pill.offsetTop - pill.offsetHeight / 2;
        scroller.current.style.setProperty("--cut", cut + "px");
      }
      stick();
      mark();
    });
    fit.observe(box);
    // Not content, which stays as tall while it has room.
    if (inner.current) fit.observe(inner.current);
    if (scroller.current) fit.observe(scroller.current);
    return () => fit.disconnect();
  }, []);

  // What's opened in the chat opens under what was clicked, which stays where
  // it is, rather than the chat keeping to its bottom.
  const opens = (e: MouseEvent) => {
    if (!(e.target as Element).closest("[aria-expanded]")) return;
    follow.current.on = false;
    setTimeout(() => {
      const el = scroller.current;
      if (el && lowest(el, content.current!) - el.scrollTop < 4)
        follow.current.on = true;
    }, 100);
  };

  return (
    <div className="relative min-w-0 flex-1">
      <div
        ref={scroller}
        data-scroller
        onScroll={(e) => {
          const el = e.currentTarget;
          const f = follow.current;
          if (!el.clientHeight) return;
          // As a reply comes in, close to the bottom is enough to catch it.
          const near = working && el.scrollTop > f.top ? 60 : 4;
          if (lowest(el, content.current!) - el.scrollTop < near) f.on = true;
          else if (el.scrollTop < f.top) f.on = false;
          f.top = el.scrollTop;
          mark();
        }}
        // A wheel or trackpad stops following as it starts to scroll up,
        // before the chat moves.
        onWheel={(e) => {
          if (e.deltaY < 0) follow.current.on = false;
        }}
        className="edges beside absolute inset-0 overflow-y-auto [scrollbar-gutter:stable_both-edges]"
      >
        {!incognito && <Veils />}
        {/* A pixel taller than the view, so a short chat bounces too. stick
            makes room for the message box. */}
        <div
          ref={content}
          data-find
          data-beside
          className={`mx-auto min-h-[calc(100%+1px)] max-w-[760px] px-6 ${incognito ? "pt-10" : "pt-[calc(var(--bar)+28px)]"}`}
        >
          <div ref={inner} className="flex flex-col gap-4">
            {open && blocks.length > 0 && (
              <div
                key={`thread:${open.chat.id}`}
                data-thread
                onClickCapture={opens}
              >
                <Thread chat={open.chat} blocks={blocks} />
              </div>
            )}
            <CloudAsk />
            <DownloadAsk />
          </div>
        </div>
      </div>
      <Composer
        ref={composer}
        scroller={scroller}
        centered={quiet}
        intro={quiet && (incognito ? <IncognitoIntro /> : <Hello />)}
        outro={quiet && incognito && <IncognitoNote />}
        onSend={() => {
          follow.current.on = follow.current.sent = true;
          stick();
        }}
      />
    </div>
  );
}

function IncognitoIntro() {
  return (
    <div className="mb-6 flex animate-fade items-center gap-2.5 text-ink">
      <Icon name="ghost" size={22} />
      <h1 className="m-0 text-[26px] font-semibold">You're incognito</h1>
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
