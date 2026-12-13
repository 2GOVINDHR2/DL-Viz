/**
 * The home page (ADR-141): the whole course as one visible sequence. Four sections in order (getting started,
 * understanding networks, how they learn, independent experimentation), each with its own entry action. The
 * navigation bar holds only Home and the theme, so this page is where every learning page is reached from.
 */
import { href } from '../router';

const UNDERSTAND = [
  {
    title: 'Inside a Neuron',
    text: 'See how a single neuron combines its inputs and then responds.',
    to: href.experiment('01'),
    control: 'go-experiment-01',
  },
  {
    title: 'From a Neuron to a Network',
    text: 'Put several neurons together and watch them decide, as a network, whether an email is suspicious.',
    to: href.page21(),
    control: 'go-page-2-1',
  },
  {
    title: 'Understanding Network Architecture',
    text: 'How the arrangement of neurons and layers decides what a network can represent.',
    to: href.page22(),
    control: 'go-page-2-2',
  },
  {
    title: 'How a Neural Network Makes Predictions',
    text: 'Follow the inputs through every layer, all the way to the prediction.',
    to: href.page23(),
    control: 'go-page-2-3',
  },
];

const LEARN_STAGES = ['Loss and prediction error', 'Gradients and backpropagation', 'Parameter updates'];

export function Home() {
  return (
    <div className="lv-home">
      <section className="lv-hero" aria-labelledby="lv-home-h">
        <h1 id="lv-home-h">Learn how neural networks work by running them</h1>
        <p>
          DL-VizLab is a lab for deep learning. You change a network, it runs for real in your browser, and
          you look at what actually happened, step by step. Follow the path below from the top.
        </p>
      </section>

      <ol className="lv-hp" aria-label="Learning path">
        <li className="lv-hp-sec" data-section="getting-started">
          <section aria-labelledby="lv-hp-1">
            <p className="lv-hp-label">Getting started</p>
            <h2 id="lv-hp-1">Getting Started with Deep Learning</h2>
            <p className="lv-hp-text">
              Where deep learning sits within artificial intelligence and machine learning, and how to read
              the lab: which numbers are computed by the engine, and which pictures are illustrations.
            </p>
            <a className="lv-btn lv-btn-primary" href={href.orientation} data-control="start-learning">
              Start here →
            </a>
          </section>
        </li>

        <li className="lv-hp-sec" data-section="understand">
          <section aria-labelledby="lv-hp-2">
            <p className="lv-hp-label">Understand neural networks</p>
            <h2 id="lv-hp-2">From one neuron to a network that predicts</h2>
            <p className="lv-hp-text">Four steps, each building on the one before.</p>
            <ol className="lv-hp-steps">
              {UNDERSTAND.map((s, i) => (
                <li key={s.control}>
                  <a className="lv-hp-step" href={s.to} data-control={s.control}>
                    <span className="lv-hp-step-n" aria-hidden="true">
                      {i + 1}
                    </span>
                    <span className="lv-hp-step-body">
                      <span className="lv-hp-step-title">{s.title}</span>
                      <span className="lv-hp-step-text">{s.text}</span>
                    </span>
                    <span className="lv-hp-step-go" aria-hidden="true">
                      →
                    </span>
                  </a>
                </li>
              ))}
            </ol>
          </section>
        </li>

        <li className="lv-hp-sec" data-section="learn">
          <section aria-labelledby="lv-hp-3">
            <p className="lv-hp-label">Understand how neural networks learn</p>
            <h2 id="lv-hp-3">How Neural Networks Learn</h2>
            <p className="lv-hp-text">
              How a network measures its error, how gradients and backpropagation find each parameter’s share
              of it, and how the parameters are updated so the network improves.
            </p>
            <ul className="lv-hp-stages" aria-label="Stages">
              {LEARN_STAGES.map((t) => (
                <li key={t}>{t}</li>
              ))}
            </ul>
            <a className="lv-btn lv-btn-primary" href={href.learning()} data-control="go-learning">
              Start How Neural Networks Learn →
            </a>
          </section>
        </li>

        <li className="lv-hp-sec lv-hp-final" data-section="experiment">
          <section aria-labelledby="lv-hp-4">
            <p className="lv-hp-label">Independent experimentation</p>
            <h2 id="lv-hp-4">Build and Train Your Own Neural Network</h2>
            <p className="lv-hp-text">
              Choose a dataset, construct your own network, train it and explore how it learns to classify
              different patterns.
            </p>
            <a className="lv-btn lv-btn-primary" href={href.buildNetwork} data-control="go-build">
              Build your network →
            </a>
          </section>
        </li>
      </ol>
    </div>
  );
}
