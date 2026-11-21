import type { ReactNode } from "react";

interface Props {
  content: ReactNode;
  children: ReactNode;
}

/** Hover/focus explanation bubble. Keyboard-focusable so it also works without a mouse. */
export default function Tooltip({ content, children }: Props) {
  return (
    <span className="tooltip-anchor" tabIndex={0}>
      {children}
      <span className="tooltip-bubble" role="tooltip">
        {content}
      </span>
    </span>
  );
}
