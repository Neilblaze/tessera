import { Faq } from "./components/Faq";
import { Footer } from "./components/Footer";
import { Graders } from "./components/Graders";
import { Header } from "./components/Header";
import { Hero } from "./components/Hero";
import { Integrations } from "./components/Integrations";
import { MathSection } from "./components/MathSection";
import { Numbers } from "./components/Numbers";
import { Pipeline } from "./components/Pipeline";
import { ReadProgress } from "./components/ReadProgress";
import { Start } from "./components/Start";
import { useSpotlight } from "./lib/motion";
import { useReveal } from "./lib/reveal";
import { useSounds } from "./lib/sound";

export function App() {
    useReveal();
    useSpotlight();
    useSounds();
    return (
        <>
            <a className="skip" href="#main">
                Skip to content
            </a>
            <Header />
            <main id="main" tabIndex={-1}>
                <Hero />
                <Numbers />
                <Pipeline />
                <Graders />
                <MathSection />
                <Integrations />
                <Faq />
                <Start />
            </main>
            <Footer />
            <ReadProgress />
        </>
    );
}
