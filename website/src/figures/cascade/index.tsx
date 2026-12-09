import * as React from "react";
import "../kit/iso.css";
import "./cascade.css";
import { detent } from "../../lib/sound";
import { Plate } from "../kit/react/draw";
import type { LegendKey } from "../kit/iso-kit";
import { HEIGHT, LABEL, WIDTH } from "./geometry.mjs";
import { mountCascade } from "./live.mjs";
import { CASCADE_PLATE, cascadeBody } from "./markup.mjs";

const BODY = { __html: cascadeBody() };

export default function CascadeFigure() {
  const stage = React.useRef<HTMLDivElement>(null);
  React.useEffect(() => {
    const node = stage.current;
    if (!node) return;
    return mountCascade(node, { onStep: detent });
  }, []);
  return (
    <div className="fig-cascade">
      <Plate
        fig={CASCADE_PLATE.fig}
        title={CASCADE_PLATE.title}
        hint={CASCADE_PLATE.hint}
        readout={CASCADE_PLATE.readout}
        keys={CASCADE_PLATE.keys as LegendKey[]}
        caption={CASCADE_PLATE.caption}
      >
        <div
          ref={stage}
          className="iso-stage cascade-stage"
          tabIndex={0}
          role="slider"
          aria-label="Cascade threshold. Arrow keys or a drag set τ, the confidence the small judge needs for its answer to stand"
          aria-valuemin={0.5}
          aria-valuemax={1}
          aria-valuenow={0.75}
        >
          <svg className="iso-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={LABEL} focusable="false" dangerouslySetInnerHTML={BODY} />
        </div>
      </Plate>
    </div>
  );
}
