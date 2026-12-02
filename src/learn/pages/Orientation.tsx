import { useEffect } from 'react';
import { href } from '../router';
import { mark } from '../status';

export function Orientation() {
  useEffect(() => mark('orientation', 'visited'), []);
  return (
    <article aria-labelledby="lv-or-h" className="lv-desktop lv-or-page">
      <p className="lv-exp-kicker">Experiment 0 · Orientation</p>
      <h1 id="lv-or-h">AI, machine learning and deep learning</h1>
      <p className="lv-lede">Three names you will hear. Each one sits inside the one before it.</p>
      <div className="lv-grid-main lv-or-main" style={{ marginTop: 'var(--lv-s5)' }}>
        <div className="lv-viz">
          <figure style={{ margin: 0 }}>
            <svg viewBox="0 0 420 300" role="img" aria-labelledby="lv-or-fig">
              <title id="lv-or-fig">
                Three nested regions: deep learning sits inside machine learning, which sits inside artificial
                intelligence.
              </title>
              <rect x="6" y="6" width="408" height="288" rx="18" className="lv-stage" />
              <text x="24" y="36" className="lv-svg-text" style={{ fontWeight: 700 }}>
                Artificial intelligence
              </text>
              <rect
                x="50"
                y="56"
                width="340"
                height="220"
                rx="16"
                fill="none"
                stroke="var(--lv-input)"
                strokeWidth="2.5"
              />
              <text x="68" y="84" className="lv-svg-text" style={{ fontWeight: 700 }}>
                Machine learning
              </text>
              <rect
                x="96"
                y="106"
                width="270"
                height="150"
                rx="14"
                fill="none"
                stroke="var(--lv-weight)"
                strokeWidth="2.5"
                strokeDasharray="7 4"
              />
              <text x="114" y="134" className="lv-svg-text" style={{ fontWeight: 700 }}>
                Deep learning
              </text>
              <text x="114" y="160" className="lv-svg-muted">
                neural networks with
              </text>
              <text x="114" y="178" className="lv-svg-muted">
                multiple layers
              </text>
              <g transform="translate(270 150)" aria-hidden="true">
                <circle cx="0" cy="10" r="7" fill="none" stroke="var(--lv-input)" strokeWidth="2" />
                <circle cx="0" cy="50" r="7" fill="none" stroke="var(--lv-input)" strokeWidth="2" />
                <circle cx="40" cy="0" r="7" fill="none" stroke="var(--lv-weight)" strokeWidth="2" />
                <circle cx="40" cy="30" r="7" fill="none" stroke="var(--lv-weight)" strokeWidth="2" />
                <circle cx="40" cy="60" r="7" fill="none" stroke="var(--lv-weight)" strokeWidth="2" />
                <circle cx="78" cy="30" r="7" fill="none" stroke="var(--lv-text)" strokeWidth="2" />
                {[10, 50].flatMap((y1) =>
                  [0, 30, 60].map((y2) => (
                    <line key={`${y1}-${y2}`} x1="7" y1={y1} x2="33" y2={y2} stroke="var(--lv-border)" />
                  )),
                )}
                {[0, 30, 60].map((y) => (
                  <line key={y} x1="47" y1={y} x2="71" y2="30" stroke="var(--lv-border)" />
                ))}
              </g>
            </svg>
            <figcaption className="lv-small lv-muted lv-or-caption">
              Each field is only part of the one around it. Some AI follows rules written by people instead of
              learning from examples, and some machine learning does not use deep neural networks.
            </figcaption>
          </figure>
        </div>
        <dl className="lv-stack lv-or-defs">
          <div className="lv-or-def" data-term="ai">
            <dt>
              <h2 className="lv-or-term">Artificial intelligence (AI)</h2>
            </dt>
            <dd>
              <p className="lv-or-meaning">
                Artificial Intelligence is about making computers{' '}
                <strong>perform tasks that are typically associated with human intelligence</strong>.
              </p>
              <p className="lv-or-example">
                For example, a computer that can play chess, recognize faces, or respond to spoken commands is
                using AI to make decisions or respond to information.
              </p>
            </dd>
          </div>
          <div className="lv-or-def" data-term="ml">
            <dt>
              <h2 className="lv-or-term">Machine learning (ML)</h2>
            </dt>
            <dd>
              <p className="lv-or-meaning">
                Machine Learning is a way of teaching computers to{' '}
                <strong>learn patterns from examples</strong> instead of requiring humans to manually define
                every rule.
              </p>
              <p className="lv-or-example">
                For example, if we show a computer thousands of pictures labelled as cats and dogs, it can
                learn to distinguish between them and classify new pictures it has never seen before.
              </p>
            </dd>
          </div>
          <div className="lv-or-def" data-term="dl">
            <dt>
              <h2 className="lv-or-term">Deep learning (DL)</h2>
            </dt>
            <dd>
              <p className="lv-or-meaning">
                Deep Learning is a type of machine learning that uses{' '}
                <strong>neural networks made up of multiple layers to learn complex patterns</strong> from
                data. These layers can help the network learn increasingly useful representations.
              </p>
              <p className="lv-or-example">
                For example, when identifying a cat in an image, a deep learning network may learn to detect
                simple patterns such as edges and textures, which can be combined into more complex features
                that help it recognize the animal.
              </p>
            </dd>
          </div>
        </dl>
      </div>
      <section className="lv-section" aria-labelledby="lv-or-lab">
        <h2 id="lv-or-lab">How this lab works</h2>
        <div className="lv-callout lv-or-lab">
          <p>
            Each experiment runs a real neural network inside your browser. When you see the label{' '}
            <span className="lv-badge-engine">Computed by the engine</span>, that number was calculated by the
            lab’s engine and read back from a record of the run. It was not drawn or made up for the lesson.
          </p>
          <p>
            Occasionally a picture explains an idea with simplified arithmetic instead. Those are always
            labelled <span className="lv-badge-demo">Illustration, not engine output</span>.
          </p>
        </div>
      </section>
      <nav className="lv-pager" aria-label="Experiment sequence">
        <a className="lv-btn" href={href.home}>
          ← Home
        </a>
        <a className="lv-btn lv-btn-primary" href={href.experiment('01')} data-control="next-experiment">
          Start Experiment 01 · Inside a Neuron →
        </a>
      </nav>
    </article>
  );
}
