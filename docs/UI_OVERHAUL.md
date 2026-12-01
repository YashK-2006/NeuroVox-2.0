# Workspace UI overhaul

The release baseline is 99595c1. Streamlit renders authentication and staff screens and mounts a shadow-root HTML workspace. Its hash router serves Story, Dashboard, History, Recording guide, Voice lab, Study results and Results. Exit demo ends a session. Canvas paints acoustic traces and SVG paints the motor report. Existing model outputs, routes and access decisions are inputs to the presentation.

The gateway supplied the mint, teal-black and fog-white palette. The previous workspace, editorial, motor, journey and account styles disagreed on theme, heading scale, gutters, buttons and plot fills. The four workspace CSS sources totaled 39,523 bytes and the three JavaScript sources totaled 57,131 bytes before this change. The gateway added 7,085 CSS and 3,647 JS bytes.

Browser captures go in [ui-screenshots](ui-screenshots/) which points to the project’s Runtime Images directory. Only the reviewed test and public-page images from this audit are included in Git. Staff workflows require authorized access. The Raspberry Pi integration remains pending.

## Shared UI

The component library is the workspace’s `#styleguide` route. Open it from a demo or authenticated session. Public information and sign-in pages use the same brand and footer with public navigation. The staff login keeps native Streamlit form controls. Guest and Google sessions keep their existing access rules.

| Layer | Source | Responsibility |
| --- | --- | --- |
| Tokens | `phase9/ui/tokens.css` | Dark surfaces, mint accent, chart selection, text and focus colors, type scale, spacing, radius, shadows, widths and motion |
| Shell | `phase9/ui_shell.py`, `shell.html`, `header.html`, `footer.html`, `navigation.html`, `shell.css` | Landmarks, skip control, bounded content, responsive menu, active page and keyboard navigation |
| Components | `workspace.css`, `styleguide.html`, `player.js` | Buttons, badges, panels, metric tiles, step indicators, accessible media sliders, tables, disclosures, loading and empty states |
| Charts and motion | `workspace.js`, `motor.js`, `motor.css`, `motion.js` | Native-time Canvas plots, SVG score and trend, screen-reader values, finite and reduced-motion transitions |
| Account surfaces | `accounts/workspace/gateway.*`, `surfaces.css` | Instrument illustration, Google action and native form styling |

A page inside the workspace gets its width and vertical rhythm from the shell. Add a section with a stable page ID, an H1 with a focus target, and the standard subtitle class. Register its hash with the existing navigator and update the browser route matrix. Use the generated data and existing empty/error branches. Add a new semantic token only when an existing token cannot describe the visual role. Package new runtime files in `scripts/package_cloud.py`.

**Page changes.** Dashboard uses both desktop columns and shows the latest session when available. Voice Lab has a state-aware recording stepper, full and segment controls, bounded plots, collapsible traces and measurement tables. Study summary tiles use the same cohort rows as the tables. The one-session history shows a dated score and interval. Multiple sessions retain the band, alert markers and a table. The Results view opens at its heading even when the test was started farther down the previous page.

**Design assumptions.** Story retains full-bleed photography. Its text aligns to the workspace gutter. Editorial illustration geometry, Canvas coordinates, range-slider values, print sizing, breakpoints and the Google SVG are structural or branded assets. Dynamic graph geometry stays with its renderer. Clinical result labels, precision, predictions and thresholds come from the existing data flow. Historical thresholds and small-denominator notes have review comments in the renderer.

**Dependencies.** The redesign adds zero browser runtime packages. The separate Node development installation uses Lighthouse for cold-load scoring, axe-core for WCAG rules, TypeScript for static checks, and Chrome Launcher/Puppeteer for auditing the real guest journey. Its measured local installation uses approximately 211 MiB. It is excluded from the Cloud package. The existing Python browser tests use Playwright. The local Latin subset of Inter retains the upstream license.

## Reproduce and review

Launch the app with `python -m streamlit run streamlit_app.py --server.port 8541`. Run `npm ci --prefix tools/ui` once and `.venv-phase9/bin/python scripts/ui_check.py` for the automated checks. The runner uses an isolated configuration and an available loopback port. To regenerate the historical captures, run `.venv-phase9/bin/python scripts/ui_baseline.py`; this assembles commit `99595c1` in a temporary directory and writes all screenshots under Runtime Images.

[Desktop comparison](ui-screenshots/review-1440.jpg) · [Laptop comparison](ui-screenshots/review-1024.jpg) · [Tablet comparison](ui-screenshots/review-768.jpg) · [Mobile comparison](ui-screenshots/review-390.jpg)

The panels on each sheet show the prior UI on the left and the new UI on the right. The prior release has no component-library screen. Raw viewport captures cover both motion settings. Populated demos use the repository’s existing acoustic **test fixture** through the normal WAV upload and server analysis path. They contain no patient recordings. The loading capture delays forwarding the original request over the test websocket, then releases it for normal processing.

Two visual reviews identified an oversized empty-waveform icon, a clipped dashboard motif, uneven dashboard card bottoms and a result heading outside the viewport after analysis. The final browser run checks the result heading explicitly.

## Verification evidence and limits

The local Chrome layout matrix covers eight workspace routes, four viewport sizes and both motion preferences. The accessibility scan covers those eight routes, four public or login surfaces and four populated or rejected test states. The browser also checks keyboard activation of the Google fallback, focus wrapping and Escape in the mobile menu, custom segment playback, and transitions through upload, analysis, Results and History. The 56 ordered pairs of workspace routes are sampled with animation frames and a long-task observer on desktop. These are browser measurements on the development Mac. No physical Raspberry Pi, microphone, production Google round trip or authenticated staff workflow was exercised.

The visual comparison uses small per-screen RGB signatures of the stable reduced-motion captures. It catches broad visual drift. The geometry assertions test header, type, footer and gutters independently. Review the full images before deliberately updating a reference with `scripts/ui_visual.py --approve`. Original captures and reviewed pairs are in `Runtime Images/ui-overhaul`.

The legacy authenticated acoustic browser harness now refers to the brand link and the custom segment player, checks the sticky header's current page and the record/play variants, and opens the compact menu on mobile. The previous assertion required a backdrop blur explicitly removed by the redesign. Its sample-specific CSV and segment-byte integrity checks require an authorized recording and authenticated browser state. This protocol was not exercised in the guest verification.

Workspace source sizes before and after (uncompressed) are **39,523 → 30,009 bytes of CSS** and **57,131 → 65,258 bytes of JavaScript**. The self-hosted Inter asset changed from **352,240 → 119,168 bytes**. These figures exclude the Streamlit framework and development tools.

**Open release gate.** Cold desktop Lighthouse audits include initial Streamlit startup and, for workspace screens, the guest entry journey. A layout trace measured CLS 0.0695 when Streamlit expanded its initial centered 736 px loading container to the 1440 px application width. This shift alone exceeds the 0.02 budget. Cold loads also transfer the Streamlit bootstrap and protocol decoder before mounting the application. The runner checks the original budgets and exits unsuccessfully when a route misses one. See the per-route results in [the Lighthouse report](ui-screenshots/lighthouse.json) and navigation measurements in [the browser report](ui-screenshots/checks.json).


| Final local run | Measured outcome |
| --- | --- |
| Layout and stable visual signatures | 64 workspace layout cases passed; 44 reduced-motion screen references matched |
| Accessibility | No serious or critical axe findings in 16 screens and states |
| Transitions | 56 ordered pairs, 1,769 sampled frames, zero unstable shell frames, zero observed long tasks over 50 ms; longest frame gap 33.4 ms |
| Lighthouse across 12 cold journeys | Performance 49–66, Accessibility 100, Best Practices 100, CLS 0.070–0.381, LCP 3.06–3.52 s |
| Build and regression | 94 runtime/operator files packaged; 34 repository tests and the separate five-test acoustic suite passed |
| Evidence | 136 baseline captures and 145 redesigned captures, plus four comparison sheets |
