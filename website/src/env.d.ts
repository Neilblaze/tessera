/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_STARS?: string;
}

declare module "virtual:tex" {
  const tex: Record<string, string>;
  export default tex;
}
