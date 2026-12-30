import { Component, type ReactNode } from "react";
import { call } from "./bridge";

// Guard keeps what can't be drawn, such as a reply made to break the page, from
// taking the window with it: instead shows in its place.
export class Guard extends Component<
  { instead: ReactNode; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(err: unknown) {
    call("page.log", { text: `couldn't draw: ${err}` }).catch(() => {});
  }

  render() {
    return this.state.failed ? this.props.instead : this.props.children;
  }
}
