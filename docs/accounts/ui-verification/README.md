# Account release verification

The WebP files are browser screenshots from local Chromium sessions. The login captures cover 360, 390, 768, 1024, 1280, 1440 and 1536 CSS pixels in both color schemes. The Google button is disabled in the local screenshot environment because it has no OAuth client. The hosted Google handoff is checked separately.

| Check | Environment | Observation |
|---|---|---|
| Sign-in and staff entry | Streamlit, Playwright and axe-core | No horizontal overflow and no detected WCAG A/AA violations in the account container across 28 route, width and theme combinations. |
| Patient enrollment | Isolated PostgreSQL 17 and browser with a controlled patient principal | A direct Voice Lab request showed consent. Personal details survived reload. Optional medical history and questionnaire answers saved. A returning principal reached the dashboard and opened Profile and My Recordings. This test starts after identity verification. |
| Staff entry | Streamlit and isolated PostgreSQL 17 | The operator changed the initial password, submitted a real TOTP generated from the disposable test seed, opened Dashboard and selected Voice Recordings. |
| Database boundaries | Restricted PostgreSQL runtime role | Twelve migrations applied. Owner isolation, patient denial, an unusable temporary staff credential, TOTP replay denial, fresh authorization, audit and session revocation checks passed. |
| Research regression suite | Local Python | 32 tests passed. |
| Mobile performance | Local patient sign-in, Lighthouse 12.8.2 | Performance 55, accessibility 100, largest contentful paint 19.7 seconds. The result includes the Streamlit client startup. |

Files beginning with **test-** show controlled patient views. **local-console** and **local-recording-library** show the dedicated staff interface against a disposable database. Database values visible in these captures belong to testing. No production patient records or participant recordings were used. Screenshots containing identity fields are masked. The **signin** and **admin-login** files show the public entry screens. The full axe results and Lighthouse measurements are provided alongside them.

The shared interface uses a locally packaged Inter font, CSS color tokens, a locally drawn decorative ribbon, a Google-branded sign-in action, a dark staff sign-in surface, visible focus and reduced-motion support. Appearance follows the device by default and can be changed in the account interface.

A completed Google callback, production enrollment, real recording and analysis, playback after redeploy, and individual staff playback require the operational provider configuration and a consenting test subject. Screenshots of a completed recording or individual analysis are pending those checks. Local UI checks do not establish production authorization or clinical accuracy.
