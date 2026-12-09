import * as React from "react";
import { detent, play } from "../../lib/sound";
import { Dots, FaceText, IsoFigure, Line, Plate, Solid } from "../kit/react/draw";
import type { Flat, LegendKey, LineTone, SolidPaths, Tone } from "../kit/iso-kit";
import { SCENE } from "./scene.mjs";
import { HEIGHT, WIDTH, carriageAt, coilAt, needleAt, pinAt } from "./view.mjs";
import { createReader, restState } from "./live.mjs";
import { CAPTION, HINT, KEYS, LABEL, TITLE } from "./words.mjs";
import "./rubric.css";

type Item =
  | { k: "s"; paths: SolidPaths; tone: Tone; crease: Tone | "none"; lit: boolean; flat: boolean; inner: Item[]; cls?: string }
  | { k: "l"; d: string; tone: LineTone; free?: boolean | "start" | "end" }
  | { k: "d"; points: Array<Flat | [number, number, number]>; size: number; tone: Tone }
  | { k: "p"; d: string; cls: string }
  | { k: "t"; transform: string; text: string; size: number }
  | { k: "clip"; id: string; d: string; items: Item[] };

const LAYERS = SCENE as unknown as Record<string, Item[]> & { holes: Item[][]; pinClip: string };

function draw(items: Item[], prefix: string, ids: string): React.ReactNode[] {
  return items.map((item, index) => {
    const key = `${prefix}${index}`;
    switch (item.k) {
      case "s":
        return (
          <Solid
            key={key}
            paths={item.paths}
            tone={item.tone}
            crease={item.crease}
            lit={item.lit}
            flat={item.flat}
            className={item.cls}
            inner={item.inner.length ? draw(item.inner, `${key}i`, ids) : undefined}
          />
        );
      case "l":
        return <Line key={key} d={item.d} tone={item.tone} free={item.free} />;
      case "d":
        return <Dots key={key} points={item.points} size={item.size} tone={item.tone} />;
      case "p":
        return <path key={key} className={item.cls} d={item.d} />;
      case "t":
        return (
          <FaceText key={key} transform={item.transform} size={item.size} tone="lo" anchor="middle">
            {item.text}
          </FaceText>
        );
      case "clip":
        return (
          <React.Fragment key={key}>
            <clipPath id={`${ids}-${item.id}`}>
              <path d={item.d} />
            </clipPath>
            <g clipPath={`url(#${ids}-${item.id})`}>{draw(item.items, `${key}c`, ids)}</g>
          </React.Fragment>
        );
    }
  });
}

const REST = restState();
const SPRING = coilAt(REST.x);
const CARRIAGE = carriageAt(REST.x);

export default function RubricFigure() {
  const ids = `rb${React.useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const root = React.useRef<HTMLDivElement>(null);
  const back = React.useRef<SVGGElement>(null);
  const front = React.useRef<SVGGElement>(null);
  const coilBack = React.useRef<SVGPathElement>(null);
  const coilFront = React.useRef<SVGPathElement>(null);
  const pin = React.useRef<SVGGElement>(null);
  const needle = React.useRef<SVGPathElement>(null);
  const live = React.useRef<HTMLSpanElement>(null);
  const holes = React.useRef<(SVGGElement | null)[]>([]);

  // static art, built once per instance (the clip ids are per instance)
  const art = React.useMemo(
    () => ({
      base: draw(LAYERS.base, "b", ids),
      frame: draw(LAYERS.frame, "f", ids),
      shaft: draw(LAYERS.shaft, "sh", ids),
      frame2: draw(LAYERS.frame2, "f2", ids),
      carriageBack: draw(LAYERS.carriageBack, "cb", ids),
      bed: draw(LAYERS.bed, "bd", ids),
      card: draw(LAYERS.card, "cd", ids),
      rack: draw(LAYERS.rack, "rk", ids),
      holes: LAYERS.holes.map((hole, i) => draw(hole, `h${i}`, ids)),
      carriageFront: draw(LAYERS.carriageFront, "cf", ids),
      pin: draw(LAYERS.pin, "p", ids),
      head: draw(LAYERS.head, "hd", ids),
      arm: draw(LAYERS.arm, "a", ids),
      dial: draw(LAYERS.dial, "d", ids),
      hub: draw(LAYERS.hub, "hb", ids),
    }),
    [ids],
  );

  React.useEffect(() => {
    const node = root.current;
    const svg = node?.querySelector("svg");
    const readout = node?.closest(".iso-plate")?.querySelector<HTMLElement>("[data-readout]");
    if (!node || !svg || !back.current || !front.current || !pin.current || !needle.current || !coilBack.current || !coilFront.current) return;
    const reader = createReader({
      root: node,
      svg,
      carriage: [back.current, front.current],
      coilBack: coilBack.current,
      coilFront: coilFront.current,
      pin: pin.current,
      holes: holes.current.filter((g): g is SVGGElement => g !== null),
      needle: needle.current,
      readout,
      live: live.current,
      onStep: detent,
      onFlip: (yes: boolean) => play(yes ? "yes" : "no"),
    });
    return () => reader.dispose();
  }, []);

  return (
    <div className="rb-fig">
      <Plate fig="Fig 1" title={TITLE} hint={HINT} readout={REST.readout} keys={KEYS as LegendKey[]} caption={CAPTION}>
        <div
          ref={root}
          className="rb"
          tabIndex={0}
          role="slider"
          aria-label="Rubric reader. Left and right arrows pick a row, Space or Enter flips its verdict."
          aria-valuemin={1}
          aria-valuemax={5}
          aria-valuenow={5}
        >
          <IsoFigure width={WIDTH} height={HEIGHT} label={LABEL}>
            {art.base}
            {art.frame}
            <path ref={coilBack} className="iso-line rb-coil" data-tone="lo" d={SPRING.back} />
            {art.shaft}
            <path ref={coilFront} className="iso-line rb-coil" data-tone="mid" d={SPRING.front} />
            {art.frame2}
            <g ref={back} transform={CARRIAGE}>
              {art.carriageBack}
            </g>
            {art.bed}
            {art.card}
            {art.rack}
            {art.holes.map((hole, i) => (
              <g
                key={`hole${i}`}
                ref={(g) => {
                  holes.current[i] = g;
                }}
                style={{ opacity: REST.latched[i] ? 1 : 0 }}
              >
                {hole}
              </g>
            ))}
            <g ref={front} transform={CARRIAGE}>
              {art.carriageFront}
              <clipPath id={`${ids}-pin`}>
                <path d={LAYERS.pinClip} />
              </clipPath>
              <g clipPath={`url(#${ids}-pin)`}>
                <g ref={pin} transform={pinAt(REST.tip)}>
                  {art.pin}
                </g>
              </g>
              {art.head}
              {art.arm}
            </g>
            {art.dial}
            <path ref={needle} className="iso-line rb-needle" data-free="start" d={needleAt(REST.dial)} />
            {art.hub}
          </IsoFigure>
        </div>
        <span ref={live} className="rb-live" aria-live="polite" />
      </Plate>
    </div>
  );
}
