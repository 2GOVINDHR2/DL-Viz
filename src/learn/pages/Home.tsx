import { href } from '../router';

export function Home() {
  return (
    <div>
      <section className="lv-hero" aria-labelledby="lv-home-h">
        <h1 id="lv-home-h">Learn how neural networks work by running them</h1>
        <p>
          DL-VizLab is a lab for deep learning. You change a network, it runs for real in your browser, and
          you look at what actually happened, step by step.
        </p>
        <div className="lv-row" style={{ marginTop: 'var(--lv-s5)' }}>
          <a className="lv-btn lv-btn-primary" href={href.orientation} data-control="start-learning">
            Start with the Orientation →
          </a>
          <a className="lv-btn" href={href.experiment('01')} data-control="go-experiment-01">
            Experiment 01 · Inside a Neuron
          </a>
          <a className="lv-btn" href={href.page21()} data-control="go-page-2-1">
            Page 2.1 · From a Neuron to a Network
          </a>
          <a className="lv-btn" href={href.page22()} data-control="go-page-2-2">
            Page 2.2 · Understanding Network Architecture
          </a>
          <a className="lv-btn" href={href.page23()} data-control="go-page-2-3">
            Page 2.3 · From Inputs to Predictions
          </a>
          <a className="lv-btn" href={href.learning()} data-control="go-learning">
            Learning · How Neural Networks Learn
          </a>
        </div>
      </section>
      <section
        aria-labelledby="lv-how-h"
        className="lv-grid-2"
        style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))' }}
      >
        <h2 id="lv-how-h" className="lv-visually-hidden">
          How it works
        </h2>
        <div className="lv-panel">
          <h3>Experiment</h3>
          <p className="lv-muted">
            Move a weight, change a layer, pick an activation. The network responds immediately.
          </p>
        </div>
        <div className="lv-panel">
          <h3>Real computation</h3>
          <p className="lv-muted">
            Nothing is animated by hand. Every value comes from the lab’s own neural-network engine, running
            on your device.
          </p>
        </div>
        <div className="lv-panel">
          <h3>Look back at every step</h3>
          <p className="lv-muted">
            A training run is recorded as it happens. You can step through that record forwards and backwards,
            from whole passes over the data down to single operations.
          </p>
        </div>
      </section>
    </div>
  );
}
