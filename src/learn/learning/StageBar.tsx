/** Where a stage sits in the experiment (ADR-120, ADR-121): built stages are links, later ones are marked. */
import { href } from '../router';
import { STAGES } from './experiment';

const stageHref = (n: number) => (n === 3 ? href.learning3() : n === 2 ? href.learning2() : href.learning());

export function StageBar({ current }: { current: number }) {
  return (
    <nav className="lr-stages" aria-label="How Neural Networks Learn: stages" data-value="stage-bar">
      <p className="lr-phase">Learning · How Neural Networks Learn</p>
      <ol>
        {STAGES.map((s) => (
          <li
            key={s.n}
            className={s.n === current ? 'lr-stage-on' : s.built ? 'lr-stage-built' : 'lr-stage-later'}
            aria-current={s.n === current ? 'step' : undefined}
            data-stage={s.n}
          >
            {s.built && s.n !== current ? (
              <a href={stageHref(s.n)} data-control={`stage-link:${s.n}`}>
                <span className="lr-stage-n">Stage {s.n}</span> {s.title}
              </a>
            ) : (
              <>
                <span className="lr-stage-n">Stage {s.n}</span> {s.title}
                {!s.built && <span className="lr-stage-soon"> · not yet available</span>}
              </>
            )}
          </li>
        ))}
      </ol>
    </nav>
  );
}
