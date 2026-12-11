/** The learning interface's frame: header with primary navigation, breadcrumbs, main region, footer. */
import { useEffect, useState, type ReactNode } from 'react';
import { isAvailable } from './available';
import { href, type Route } from './router';
import { level1ById } from '../experiments/level1';

type Theme = 'system' | 'light' | 'dark';
const THEME_KEY = 'dl-vizlab.theme.v1';

function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const t = globalThis.localStorage?.getItem(THEME_KEY);
      return t === 'light' || t === 'dark' ? t : 'system';
    } catch {
      return 'system';
    }
  });
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'system') root.removeAttribute('data-theme');
    else root.setAttribute('data-theme', theme);
    try {
      globalThis.localStorage?.setItem(THEME_KEY, theme);
    } catch {
      // A preference only; without storage it lasts for this page.
    }
  }, [theme]);
  return [theme, setTheme];
}

export function crumbs(route: Route): { label: string; href?: string }[] {
  const base = [{ label: 'Home', href: href.home }];
  // The stripped interface has no levels (ADR-115): every page sits directly under Home.
  if (!isAvailable(route)) return [...base, { label: 'Not available' }];
  switch (route.page) {
    case 'orientation':
      return [...base, { label: 'Orientation' }];
    case 'page21':
      return [...base, { label: 'Page 2.1 · From a Neuron to a Network' }];
    case 'page22':
      return [...base, { label: 'Page 2.2 · Understanding Network Architecture' }];
    case 'page23':
      return [...base, { label: 'Page 2.3 · From Inputs to Predictions' }];
    case 'learning':
      return [...base, { label: `Learning · How Neural Networks Learn · Stage ${route.stage}` }];
    case 'trainingLab':
      return [...base, { label: 'Learning · Training Lab' }];
    case 'buildNetwork':
      return [...base, { label: 'Learning · Build a Network' }];
    case 'experiment': {
      const e = level1ById(route.id);
      return [...base, { label: e ? `Experiment ${e.id}` : 'Experiment' }];
    }
    case 'notFound':
      return [...base, { label: 'Not found' }];
    default:
      return [{ label: 'Home' }];
  }
}

export function Shell({ route, children }: { route: Route; children: ReactNode }) {
  const [theme, setTheme] = useTheme();
  const section =
    route.page === 'home'
      ? 'home'
      : route.page === 'orientation'
        ? 'orientation'
        : route.page === 'page21'
          ? 'page21'
          : route.page === 'page22'
            ? 'page22'
            : route.page === 'page23'
              ? 'page23'
              : route.page === 'learning'
                ? 'learning'
                : route.page === 'trainingLab'
                  ? 'trainingLab'
                  : route.page === 'buildNetwork'
                    ? 'buildNetwork'
                    : route.page === 'experiment' && isAvailable(route)
                      ? `experiment-${route.id}`
                      : null;
  const trail = crumbs(route);
  return (
    <div className="lv-root">
      <a
        className="lv-skip"
        href="#lv-main"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById('lv-main')?.focus();
        }}
      >
        Skip to content
      </a>
      <header className="lv-header">
        <div className="lv-header-inner">
          <a className="lv-brand" href={href.home}>
            <svg className="lv-brand-mark" viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="5" cy="7" r="3" fill="var(--lv-input)" />
              <circle cx="5" cy="17" r="3" fill="var(--lv-input)" />
              <circle cx="19" cy="12" r="3.5" fill="none" stroke="var(--lv-text)" strokeWidth="2" />
              <path d="M8 7.5 15.6 11.3M8 16.5l7.6-3.8" stroke="var(--lv-weight)" strokeWidth="2" />
            </svg>
            DL-VizLab
          </a>
          <nav className="lv-nav" aria-label="Main">
            <a href={href.home} aria-current={section === 'home' ? 'page' : undefined}>
              Home
            </a>
            <a href={href.orientation} aria-current={section === 'orientation' ? 'page' : undefined}>
              Orientation
            </a>
            <a href={href.experiment('01')} aria-current={section === 'experiment-01' ? 'page' : undefined}>
              Experiment 01
            </a>
            <a
              href={href.page21()}
              aria-current={section === 'page21' ? 'page' : undefined}
              title="Page 2.1 · From a Neuron to a Network"
            >
              Page 2.1
            </a>
            <a
              href={href.page22()}
              aria-current={section === 'page22' ? 'page' : undefined}
              title="Page 2.2 · Understanding Network Architecture"
            >
              Page 2.2
            </a>
            <a
              href={href.page23()}
              aria-current={section === 'page23' ? 'page' : undefined}
              title="Page 2.3 · From Inputs to Predictions"
            >
              Page 2.3
            </a>
            <a
              href={href.learning()}
              aria-current={section === 'learning' ? 'page' : undefined}
              title="Learning · How Neural Networks Learn"
            >
              Learning
            </a>
            <a
              href={href.trainingLab}
              aria-current={section === 'trainingLab' ? 'page' : undefined}
              title="Training Lab · train the network yourself"
            >
              Training Lab
            </a>
            <a
              href={href.buildNetwork}
              aria-current={section === 'buildNetwork' ? 'page' : undefined}
              title="Build a Network · build and train your own neural network"
            >
              Build a Network
            </a>
            <label className="lv-small lv-row" style={{ gap: 6, marginLeft: 8 }}>
              <span className="lv-muted">Theme</span>
              <select
                className="lv-select"
                value={theme}
                onChange={(e) => setTheme(e.target.value as Theme)}
                data-control="theme"
              >
                <option value="system">System</option>
                <option value="light">Light</option>
                <option value="dark">Dark</option>
              </select>
            </label>
          </nav>
        </div>
      </header>
      <main id="lv-main" className="lv-main" tabIndex={-1}>
        {trail.length > 1 && (
          <nav className="lv-crumbs" aria-label="Breadcrumb">
            <ol>
              {trail.map((c, i) => (
                <li key={i}>
                  {c.href && i < trail.length - 1 ? (
                    <a href={c.href}>{c.label}</a>
                  ) : (
                    <span aria-current="page">{c.label}</span>
                  )}
                </li>
              ))}
            </ol>
          </nav>
        )}
        {children}
      </main>
      <footer className="lv-footer">
        <div className="lv-footer-inner">
          <span>Everything runs in your browser: no account, no server, nothing sent anywhere.</span>
          <span>
            Every number labelled “Computed by the engine” comes from a real run of the DL-VizLab engine.
          </span>
        </div>
      </footer>
    </div>
  );
}
