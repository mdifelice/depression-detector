import { useEffect, useRef } from "react";
import { useTranslation } from "react-i18next";

interface RichTextEditorProps {
  value: string;
  onChange: (html: string) => void;
  placeholder?: string;
}

type Command =
  | "bold"
  | "italic"
  | "underline"
  | "insertUnorderedList"
  | "insertOrderedList"
  | "createLink"
  | "removeFormat";

export default function RichTextEditor({
  value,
  onChange,
  placeholder,
}: RichTextEditorProps) {
  const { t } = useTranslation();
  const editorRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const editor = editorRef.current;
    if (!editor) return;
    // Only sync external changes; never rewrite the DOM while the user types,
    // otherwise the caret would jump to the start on every keystroke.
    if (document.activeElement === editor) return;
    if (editor.innerHTML !== (value || "")) {
      editor.innerHTML = value || "";
    }
  }, [value]);

  const emitChange = () => {
    const editor = editorRef.current;
    if (editor) onChange(editor.innerHTML);
  };

  const runCommand = (command: Command, argument?: string) => {
    const editor = editorRef.current;
    if (!editor) return;
    editor.focus();

    if (command === "createLink") {
      const url = window.prompt(t("editor.linkPrompt"), "https://");
      if (!url) return;
      document.execCommand("createLink", false, url);
    } else {
      document.execCommand(command, false, argument);
    }
    emitChange();
  };

  const toolbar: Array<{ command: Command; label: string; content: string }> = [
    { command: "bold", label: t("editor.bold"), content: "B" },
    { command: "italic", label: t("editor.italic"), content: "I" },
    { command: "underline", label: t("editor.underline"), content: "U" },
    {
      command: "insertUnorderedList",
      label: t("editor.bulletList"),
      content: "•",
    },
    {
      command: "insertOrderedList",
      label: t("editor.numberedList"),
      content: "1.",
    },
    { command: "createLink", label: t("editor.link"), content: "🔗" },
    {
      command: "removeFormat",
      label: t("editor.clearFormat"),
      content: "Tx",
    },
  ];

  return (
    <div className="rich-text-editor">
      <div className="rich-text-toolbar">
        {toolbar.map((item) => (
          <button
            key={item.command}
            type="button"
            title={item.label}
            aria-label={item.label}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => runCommand(item.command)}
          >
            {item.content}
          </button>
        ))}
      </div>
      <div
        ref={editorRef}
        className="rich-text-content"
        contentEditable
        role="textbox"
        aria-multiline="true"
        data-placeholder={placeholder || ""}
        onInput={emitChange}
        onBlur={emitChange}
        suppressContentEditableWarning
      />
    </div>
  );
}
