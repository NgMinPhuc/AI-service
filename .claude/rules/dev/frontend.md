---
paths:
  - "**/*.{tsx,jsx,vue,svelte,astro,html,css,scss,sass,less}"
  - "**/{components,pages,views,screens,layouts,ui}/**"
---
# Frontend Rules (any framework)

## Every UI state is designed
- Each data-driven view handles: **loading, empty, error, success**, plus partial and permission-denied where relevant. No blank screens, and no infinite spinners without a timeout or retry.
- Errors shown to users are actionable ("Couldn't save. Retry"), never raw stack traces or codes alone.

## Components & state
- Split container (data, effects) from presentational (props in, events out) components. Presentational components have no fetching.
- Keep state as local as possible. Lift it only when shared. Server data lives in a data/cache layer, not duplicated into global state.
- Derive values instead of syncing copies of state. One source of truth per piece of data.
- Clean up on unmount: abort fetches, unsubscribe listeners, clear timers, close sockets.
- Handle races: ignore stale responses, so the last request wins for search and filters.

## Accessibility (WCAG 2.2 AA baseline)
- Semantic HTML first (`button`, `a`, `label`, headings in order). Use ARIA only when no native element fits.
- Everything works with the keyboard: visible focus, logical tab order, focus trapped in modals and restored on close.
- Every input has a label; every meaningful image has alt text. Color is never the only signal. Text contrast is at least 4.5:1.
- Respect `prefers-reduced-motion` and `prefers-color-scheme`. Support zoom up to 200% without breaking the layout.

## Forms
- Validate on the client for UX and **always again on the server**. Show errors inline, next to the field, and keep the user's input.
- Disable or guard double-submits. Use idempotency on the backend for payments and orders.

## Performance
- Budgets: watch the JS bundle size and Core Web Vitals (LCP, INP, CLS) for key pages.
- Code-split by route. Lazy-load below-the-fold and heavy components. Virtualize long lists.
- Optimize images: modern formats, explicit width and height (prevents layout shift), responsive sizes, lazy loading.
- Avoid needless re-renders: stable keys (never array indexes for dynamic lists), memoize only when measured.

## Security
- Never inject unsanitized HTML (`innerHTML`, `dangerouslySetInnerHTML`, `v-html`) from user data.
- No secrets in client code or env vars bundled to the browser. Everything shipped is public.
- Store tokens in `HttpOnly` cookies rather than `localStorage` when possible.

## i18n & consistency
- No hard-coded user-facing strings when the app is localized. Format dates, numbers and currency with locale APIs.
- Use design-system components and tokens (color, spacing, typography). No one-off hex values or magic pixel sizes.
