import * as React from "react";
import "../kit/iso.css";
import "./progress.css";
import { detent } from "../../lib/sound";
import { Plate } from "../kit/react/draw";
import type { LegendKey } from "../kit/iso-kit";
import { HEIGHT, LABEL, WIDTH } from "./geometry.mjs";
import { mountProgress } from "./live.mjs";
import { PROGRESS_PLATE, progressBody } from "./markup.mjs";
import { STEPS } from "./model.mjs";

const BODY = { __html: progressBody() };

export default function ProgressFigure() {
  const stage = React.useRef<HTMLDivElement>(null);
  React.useEffect(() => {
    const node = stage.current;
    if (!node) return;
    return mountProgress(node, { onStep: detent });
  }, []);
  return (
    <div className="fig-progress">
      <Plate
        fig={PROGRESS_PLATE.fig}
        title={PROGRESS_PLATE.title}
        hint={PROGRESS_PLATE.hint}
        readout={PROGRESS_PLATE.readout}
        keys={PROGRESS_PLATE.keys as LegendKey[]}
        caption={PROGRESS_PLATE.caption}
      >
        <div
          ref={stage}
          className="iso-stage progress-stage"
          tabIndex={0}
          role="slider"
          aria-label="An agent run, step by step. Arrow keys or a drag move through its steps"
          aria-valuemin={0}
          aria-valuemax={STEPS}
          aria-valuenow={0}
        >
          <svg className="iso-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={LABEL} focusable="false" dangerouslySetInnerHTML={BODY} />
        </div>
      </Plate>
    </div>
  );
}
