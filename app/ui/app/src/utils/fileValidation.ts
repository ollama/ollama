import { mediaType } from "@/utils/imageUtils";
import type { ImageData } from "@/types/webview";
import { AUDIO_EXTENSIONS, importRecording } from "./audioImport";
import type { Model } from "@/gotypes";
// Shared file validation logic used by both FileUpload and native dialog selection

export const TEXT_FILE_EXTENSIONS = [
  "pdf",
  "docx",
  "txt",
  "md",
  "csv",
  "json",
  "xml",
  "html",
  "htm",
  "js",
  "jsx",
  "ts",
  "tsx",
  "py",
  "java",
  "cpp",
  "c",
  "cc",
  "h",
  "cs",
  "php",
  "rb",
  "go",
  "rs",
  "swift",
  "kt",
  "scala",
  "sh",
  "bat",
  "yaml",
  "yml",
  "toml",
  "ini",
  "cfg",
  "conf",
  "log",
  "rtf",
];

export const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp"];

export function isAudioFile(filename: string) {
  return mediaType(filename) === "audio/wav";
}

export interface FileValidationOptions {
  maxFileSize?: number; // in MB
  allowedExtensions?: string[];
  hasVisionCapability?: boolean;
  selectedModel?: Model | null;
  customValidator?: (file: File) => { valid: boolean; error?: string };
}

export interface ValidationResult {
  valid: boolean;
  error?: string;
}

export function validateFile(
  file: File,
  options: FileValidationOptions = {},
): ValidationResult {
  const {
    maxFileSize = 10,
    allowedExtensions = [
      ...TEXT_FILE_EXTENSIONS,
      ...IMAGE_EXTENSIONS,
      ...AUDIO_EXTENSIONS,
    ],
    customValidator,
  } = options;

  const MAX_FILE_SIZE = maxFileSize * 1024 * 1024; // Convert MB to bytes
  const fileExtension = file.name.toLowerCase().split(".").pop();

  // Custom validation first
  if (customValidator) {
    const customResult = customValidator(file);
    if (!customResult.valid) {
      return customResult;
    }
  }

  // File extension validation
  if (!fileExtension || !allowedExtensions.includes(fileExtension)) {
    return { valid: false, error: "File type not supported" };
  }

  // File size validation
  if (file.size > MAX_FILE_SIZE) {
    return { valid: false, error: "File too large" };
  }

  return { valid: true };
}

export function desktopFile({ filename, dataURL }: ImageData) {
  const split = dataURL.indexOf(",");
  const type = dataURL.slice(5, dataURL.indexOf(";"));
  const binary = atob(dataURL.slice(split + 1));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  return new File([bytes], filename, { type });
}

// Helper function to read file as Uint8Array
export function readFileAsBytes(file: File): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const arrayBuffer = reader.result as ArrayBuffer;
      resolve(new Uint8Array(arrayBuffer));
    };
    reader.onerror = () => reject(reader.error);
    reader.readAsArrayBuffer(file);
  });
}

// Process multiple files with validation
export async function processFiles(
  files: File[],
  options: FileValidationOptions = {},
): Promise<{
  validFiles: Array<{ filename: string; data: Uint8Array; type?: string }>;
  errors: Array<{ filename: string; error: string }>;
}> {
  const validFiles: Array<{
    filename: string;
    data: Uint8Array;
    type?: string;
  }> = [];
  const errors: Array<{ filename: string; error: string }> = [];

  for (const file of files) {
    const validation = validateFile(file, options);

    if (!validation.valid) {
      errors.push({
        filename: file.name,
        error: validation.error || "File validation failed",
      });
      continue;
    }

    try {
      const prepared = await importRecording(file);
      const fileBytes = await readFileAsBytes(prepared);
      if (
        isAudioFile(prepared.name) &&
        (String.fromCharCode(...fileBytes.slice(0, 4)) !== "RIFF" ||
          String.fromCharCode(...fileBytes.slice(8, 12)) !== "WAVE")
      ) {
        errors.push({ filename: file.name, error: "Invalid WAV file" });
        continue;
      }
      validFiles.push({
        filename: prepared.name,
        data: fileBytes,
        type: prepared.type || undefined,
      });
    } catch (error) {
      errors.push({
        filename: file.name,
        error: error instanceof Error ? error.message : "Error reading file",
      });
    }
  }

  return { validFiles, errors };
}
