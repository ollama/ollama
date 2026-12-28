import { describe, expect, it, vi } from "vitest";
import { connectPickers } from "./nativeBridge";

describe("desktop pickers", () => {
  it("does not advertise native actions in a normal browser", () => {
    const host = {} as Window;
    connectPickers(host);
    expect(host.webview).toBeUndefined();
  });

  it("calls the zero-argument Go bindings without a promise result", async () => {
    const host = {} as Window;
    host.selectFiles = vi.fn(() => host.__selectFilesCallback?.(null));
    host.selectModelsDirectory = vi.fn(() =>
      host.__selectModelsDirectoryCallback?.(null),
    );
    host.selectWorkingDirectory = vi.fn(() =>
      host.__selectWorkingDirectoryCallback?.(null),
    );
    connectPickers(host);
    await host.webview!.selectMultipleFiles!();
    await host.webview!.selectModelsDirectory!();
    await host.webview!.selectWorkingDirectory!();
    expect(host.selectFiles).toHaveBeenCalledWith();
    expect(host.selectModelsDirectory).toHaveBeenCalledWith();
    expect(host.selectWorkingDirectory).toHaveBeenCalledWith();
  });

  it("distinguishes cancellation from a folder that cannot be read", async () => {
    const host = {} as Window;
    const project = {
      id: "opaque",
      name: "examples",
      entries: ["src/"],
      truncated: false,
    };
    host.selectWorkingDirectory = vi
      .fn()
      .mockImplementationOnce(() =>
        host.__selectWorkingDirectoryCallback?.(null),
      )
      .mockImplementationOnce(() =>
        host.__selectWorkingDirectoryCallback?.({ error: "Access denied" }),
      )
      .mockImplementationOnce(() =>
        host.__selectWorkingDirectoryCallback?.(project),
      );
    connectPickers(host);
    const choose = host.webview!.selectWorkingDirectory!;
    await expect(choose()).resolves.toBeNull();
    await expect(choose()).rejects.toThrow("Access denied");
    await expect(choose()).resolves.toEqual(project);
    expect(host.__selectWorkingDirectoryCallback).toBeUndefined();
  });

  it("keeps the first dialog active across a second click and recovers after failure", async () => {
    const host = {} as Window;
    host.selectFiles = vi
      .fn()
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockImplementationOnce(() =>
        host.__selectFilesCallback?.([
          { filename: "a", path: "a", dataURL: "" },
        ]),
      );
    connectPickers(host);
    const first = host.webview!.selectMultipleFiles!();
    await expect(host.webview!.selectFile!()).resolves.toBeNull();
    await expect(first).rejects.toThrow(
      "Couldn’t open the file chooser. Try again.",
    );
    await expect(host.webview!.selectFile!()).resolves.toMatchObject({
      filename: "a",
    });
    expect(host.selectFiles).toHaveBeenCalledTimes(2);
  });
});

it("passes media filters and speech data to the correct dedicated picker", async () => {
  const host = {} as Window;
  host.selectMedia = vi.fn(async () =>
    host.__selectMediaCallback?.({
      filename: "recording.wav",
      dataURL: "data:audio/wav;base64,AAAA",
    }),
  );
  host.saveSpeech = vi.fn(async () => host.__saveSpeechCallback?.(true));
  connectPickers(host);
  const value = await host.webview!.selectMedia!("audio");
  expect(value?.filename).toBe("recording.wav");
  expect(host.selectMedia).toHaveBeenCalledWith("audio");
  expect(await host.webview!.saveSpeech!("AAAA")).toBe(true);
  expect(host.saveSpeech).toHaveBeenCalledWith("AAAA");
  expect(host.__saveSpeechCallback).toBeUndefined();
});
