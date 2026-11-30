# Deploy the NeuroVox recording library

Community Cloud runs `streamlit_app.py` with Python 3.12. Google authenticates the browser through Streamlit 1.67.0. A dedicated managed PostgreSQL database stores account and analysis data. An AWS S3 general-purpose private bucket holds audio. The app uses a restricted PostgreSQL login and an IAM principal. There is no Supabase Auth session. The operator’s database owner and AWS administrative credentials stay off the app host.

## 1. Prepare the providers

1. Create a dedicated managed PostgreSQL database (PostgreSQL 17 tested locally). Require encrypted transport and a verifiable server certificate. For a host with a publicly trusted certificate use the supplied DSN with `sslrootcert=system`. Choose a plan, backup schedule, restore window, region and access controls appropriate for the recordings. Document the actual settings.
2. In a private operator shell, set `NV_OPERATOR_DSN` to the database-owner connection string including certificate verification. A password manager or libpq service/password file avoids shell history. Apply each numbered migration **once**, in order. The owner needs permission to create the dedicated login and schema. Configure its password interactively.

   ```sh
   python -m accounts.manage migrate
   psql "$NV_OPERATOR_DSN" -X -c '\password nv_runtime'
   ```

   Keep `nv_runtime` outside other roles, with no schema ownership, policy-writing or admin-grant privileges. The server resolves a signed Google issuer/subject, checks the audience, verified email and expiry, and sets transaction-local identity parameters. PostgreSQL row-level policies constrain ownership, ready-state administrator reads, acceptance and audit inserts. Never expose this login to a client or SQL-query endpoint. Verify TLS and the actual runtime role against the chosen host.
3. Create a dedicated **never-versioned** S3 bucket. Select Bucket owner enforced, all four Block Public Access options, default SSE-S3 encryption, and HTTPS-only access. Disable website hosting, cross-account grants, replication and expiry rules on active takes. Check for backup jobs or object-lock rules. Give a dedicated IAM user the permissions in `runtime-iam.json` after substituting the bucket name. No console access, additional attached/group policies, access points or bucket-policy grants to others. Rotate its programmatic key through Cloud secrets. In IAM Policy Simulator, check Get/Put/DeleteObject on `takes/*`, denied access to other buckets and denied PutBucketPolicy/PutBucketPublicAccessBlock/PutObjectAcl. Check any resource policies and organization restrictions separately. The runtime confirms the STS ARN, expected bucket owner, public access block, ownership controls and versioning before accessing audio. Actual saving and retrieval with this identity are still required.
4. In **Google Cloud Console → Google Auth Platform**, select your project. Configure Branding, Audience and Data Access for OpenID, email and profile. In testing mode add the actual consenting test accounts. In **Clients → Create client → Web application**, register these exact **authorized redirect URIs**, without fragments or trailing slashes.

   | Environment | Authorized redirect |
   |---|---|
   | Local | `http://localhost:8541/oauth2callback` |
   | Community Cloud | `https://neurovox-2-0.streamlit.app/oauth2callback` |

   The app calls `st.login()` using the default Google provider, reads verified claims via `st.user` and signs out with `st.logout()`. Google produces user tokens during the actual browser exchange. Do not create or paste a user token. Leave token exposure and trusted-header mapping disabled. [Streamlit authentication](https://docs.streamlit.io/develop/concepts/connections/authentication) · [Streamlit login configuration](https://docs.streamlit.io/develop/api-reference/user/st.login) · [Google OpenID Connect](https://developers.google.com/identity/openid-connect/openid-connect)

## 2. Review the policies and configure the app

Copy `.streamlit/secrets.example.toml` to the ignored `.streamlit/secrets.toml` locally. Replace every placeholder. Use the localhost redirect for local testing. Open the app using **localhost**, matching the redirect host. Generate a stable cookie secret privately, for example with `openssl rand -hex 32`. Use separate secrets and provider resources for staging and production.

Fill in the actual operator, monitored contact, policy version, effective date, audit-retention schedule and provider backup/restore practices. Review the complete rendered Terms and Privacy with the operator. Specify how long audit logs and backups survive and how deletions will be reapplied before a restored database is opened for access. Implement the stated audit purge schedule outside Streamlit. Never paste secrets, identity spreadsheets, recordings or backup dumps into the repository. The operator can inspect the exact accepted texts in `nv.policy` by joining `nv.acceptance.policy` to its digest.

```sh
python3.12 -m venv .venv-phase9
.venv-phase9/bin/python -m pip install -r requirements.txt
.venv-phase9/bin/python -m accounts.manage activate-policy
.venv-phase9/bin/python -m accounts.manage check-runtime
env -u PHASE8_UNLOCK .venv-phase9/bin/streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8541
```

Open `http://localhost:8541`. Without secrets Home, Recording Guide, Study Results and both operator-incomplete policy drafts remain readable. Google sign-in requires the Google authentication settings. Profile creation and Voice Lab also require the recording store and published policy. Use the root requirements on Cloud. The audio and PostgreSQL packages use binary wheels on supported Python 3.12 Linux platforms. No database server or system audio-capture daemon runs on the app host.

To change either policy or its deployment-specific facts, assign a new version and effective date, review the documents, run `activate-policy` and update the app’s configuration. Writes stop during a policy mismatch. Existing accepted versions remain in the database. Owners can still manage their existing takes. Never silently edit a previously activated version.

## 3. Package and deploy to Community Cloud

The research checkout also contains historical experiment files. Create an allowlisted release tree **outside** it. This packages only the runtime, migrations, docs, licensed font, existing NeuroVox editorial media, model definitions and aggregate result files.

```sh
python3.12 scripts/package_cloud.py ../neurovox-cloud-release
```

For the first release from the repository root, publish the clean tree to a dedicated branch in the same GitHub repository. Use an empty destination for each build. For a subsequent release, fast-forward the existing release branch from its latest commit and copy in the newly packaged tree, reviewing removed or changed files.

```sh
repo_remote=$(git remote get-url origin)
git -C ../neurovox-cloud-release init -b streamlit-cloud
git -C ../neurovox-cloud-release add .
git -C ../neurovox-cloud-release commit -m "Deploy NeuroVox recording workspace"
git -C ../neurovox-cloud-release remote add origin "$repo_remote"
git -C ../neurovox-cloud-release push -u origin streamlit-cloud
```

In Streamlit Community Cloud select repository **YashK-2006/NeuroVox-2.0**, branch **streamlit-cloud**, entry **streamlit_app.py**, Python **3.12**. For the existing hostname, confirm the app actually targets this branch before rolling it out. If the deployment must be recreated to change its source, coordinate the cutover with the owner. Paste the populated TOML in **App settings → Secrets** with the **hosted** redirect URI. Reboot and test at the actual HTTPS hostname. A changed hostname requires updating Google and Streamlit. The shared secret and both external stores must survive redeploys. Keep private raw audio out of Git, public static assets, telemetry and screenshots.

## 4. First administrator and revocation

The intended administrator must Google-sign in, accept the policy and create a profile. In Profile they can see their verified Google subject. In the trusted operator console confirm the intended person and the database row’s verified Google identity and subject before granting anything. Use the subject from the approved identity. An email, display name or signup order alone is insufficient.

```sh
read -r NV_ADMIN_SUBJECT
.venv-phase9/bin/python -m accounts.manage grant-admin --subject "$NV_ADMIN_SUBJECT"
# To revoke
.venv-phase9/bin/python -m accounts.manage revoke-admin --subject "$NV_ADMIN_SUBJECT"
```

Refresh the account menu. Opening an admin list fetches at most 21 metadata rows for a 20-item page. A detail request and a playback request reauthorize against PostgreSQL. Audit entries record the actor, recording, UTC timestamp, request type and authorization outcome. To inspect aggregate events privately, run `SELECT kind,outcome,count(*) FROM nv.access_event GROUP BY kind,outcome;` as the operator. Playback authorization alone cannot establish how long anyone listened.

## 5. Recovery, limits and deletion

Save explicitly confirms the disclosed administrator access. A fresh server UUID identifies the current take’s save intent. Each owner/operation pair is unique. Metadata and a frozen analysis snapshot commit pending, then the private SHA-256-checked upload completes under a row lock, followed by ready-state publication. Retrying the same take in the same session uses the original operation. A separate capture/upload gets a separate operation even if its bytes match. The user can remove an incomplete take. A new browser session can lose an unsaved take.

The app accepts uncompressed integer PCM or floating-point WAV, mono or stereo, 8–96 kHz. Stereo is averaged for analysis. Vowels allow up to 30 s/12 MiB and passages up to 300 s/40 MiB. The separate decoded limit is six million channel samples. The operator can lower the size and sample caps through the secrets example. For playback the app verifies the original bytes and renders mono PCM plus the bounded segment from saved indices. CSV and result details come from the stored snapshot. No training job reads this database or bucket.

Deletion marks a record unavailable for playback before attempting object removal. A small owner/operation tombstone prevents replay of the former Save. Removing the object and database row also removes the analysis. The owner can retry incomplete cleanup. Run the commands below on a trusted, scheduled operator host with both the operator DSN and restricted S3 settings. Run daily and after interruptions. Dry runs inspect without writing. Monitor failures.

```sh
.venv-phase9/bin/python -m accounts.manage reconcile
.venv-phase9/bin/python -m accounts.manage reconcile --apply
```

Policy activation binds the database to its dedicated bucket, AWS account and region. The reconciler verifies both operator and runtime connections refer to this binding. Give each database its own bucket. Moving audio to a different bucket requires a deliberate operator migration.

The reconciler retries deletions, verifies and publishes intact pending uploads older than 24 hours, drops abandoned pending rows with missing objects, and removes unreferenced UUID-named objects older than 24 hours under `takes/`. An access error or integrity mismatch stops the run for investigation. After a database restore, keep the app offline and reconcile against the actual bucket and deletion history before reopening it. Prior audio or metadata backups follow the operator’s documented policy. [Amazon S3 Block Public Access](https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html) · [S3 deletion behavior](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeletingObjects.html)

In Streamlit 1.67.0, the built-in image and video routes returned identical bytes to a second isolated browser session using copied media URLs. The video check used the existing public editorial film (HTTP 200 in both sessions, 1,251,111 bytes). Private audio, segments, waveforms and CSVs therefore travel over the authorized Streamlit session. No S3 signed URL or Streamlit public media URL is issued. Revocation prevents the next privileged request. Previously delivered audio, exports and currently buffered playback cannot be recalled. Sign out on a shared device. Every server request checks identity expiry; a different browser tab can remain signed in until its own session ends or expires.

## 6. Live acceptance run

Use two real, consenting account owners and an explicitly authorized administrator. Each volunteer uses their own approved audio. Keep participant identities, recording IDs and screenshots containing personal information out of Git. Capture empty or protected views only with permission, concealing account identifiers.

| Check | Evidence the operator should collect privately |
|---|---|
| Consent and decline | Decline after Google login, verify no new account. Accept, refresh and repeat from another tab. Verify one account and one acceptance for the version. |
| Genuine saves | Save one microphone take and one uploaded WAV across the two accounts. Confirm unsaved audio stays outside both libraries. Compare original and reopened duration, interval, values, units and CSV bytes. |
| Persistence | Sign out, reboot or redeploy with the same external stores, sign back in and play the same saved recording and bounded excerpt. |
| Isolation | With the second account, open the first recording’s direct detail link. Verify read, playback, CSV, rename and deletion remain unavailable. Compare is limited to the owner’s records. |
| Administrator | Search/filter to find each authorized take, play both, inspect the resulting audit events, revoke the role and request playback again in the open tab. |
| Recovery | In isolated staging, temporarily remove PutObject permission, save an approved take, restore permission, retry the same Save without refreshing and verify exactly one ready row. Repeat an interrupted cleanup and inspect the reconciliation dry run. |
| Deletion and consent changes | Confirm owner deletion hides a take for both roles. Activate a real revised policy in staging, verify history remains usable, new saves require acceptance and both accepted texts remain recoverable. |
| Accessibility | Complete keyboard and mobile signup, explicit save, empty history, playback and admin browsing with real authorized accounts. Capture screenshots only with permission. |

Local evidence includes anonymous route checks, responsive keyboard navigation, the media isolation finding, and migrations against an empty PostgreSQL database. Authenticated acceptance, provider operations, role revocation and end-to-end persistence require the live run above.

## Mobile authentication and staff console

The app retains Streamlit Google OIDC, PostgreSQL and private S3. Mobile authentication uses Twilio Verify. Supabase phone auth introduces a second account/session database and SMS configuration. Firebase phone auth introduces client-side Firebase identity and reCAPTCHA. Verify checks the challenge on the trusted server and lets both sign-in methods share the existing NeuroVox account, consent and recording permissions. [Verify API](https://www.twilio.com/docs/verify/api/verification-check) · [Supabase phone authentication](https://supabase.com/docs/guides/auth/phone-login) · [Firebase web phone authentication](https://firebase.google.com/docs/auth/web/phone-auth)

Configure two separate six-digit SMS Verify services, one for sign-in/linking and one for staff MFA. Enable Verify Fraud Guard, restrict destination countries to approved regions, configure Indian messaging registration where applicable and set billing alerts. The backend uses the restricted credential in the example secrets. Session challenges allow five checks in five minutes, at most one send per number per minute and five sends per number or client address per hour. The deployment-wide ceiling is 200 sends per hour. The API key and SMS code never enter an application URL. Google and mobile identities are linked only after a signed-in Google account verifies the new number. A conflicting independent profile requires an operator review.

Apply all migrations in numeric order on a new database. For an existing installation start at the first unapplied migration. Activate a **new** policy version before collecting medical information. A user consents to saving tests at Voice Lab entry. Validated audio is saved after processing; the same operation ID is used on retry. Reconcile abandoned objects and pending metadata using the existing operator job. No research audio enters personal accounts.

Use the offline command `python -m accounts.manage grant-super --subject VERIFIED_GOOGLE_SUBJECT` for an explicitly approved, already enrolled Google account. Enter its independently approved second-factor number privately at the hidden prompt. A real staff member signs in at `/?page=admin-login`. Apply granular permissions through Administrator Management. Role changes and revocations invalidate previous step-up proofs. A staff proof lasts 20 minutes; sensitive actions require verification in the preceding five minutes. A Google session alone has no administrative privileges. OTP provider sign-in failures that happen before the callback are visible to the identity provider, not the application.

Mobile sessions last eight hours. The server stores only a token digest; the opaque bearer is held in same-origin tab session storage. Reloading the tab restores the session. Closing the tab clears browser storage. Signing out revokes the server session when PostgreSQL is reachable. A disconnected server cannot revoke an already copied bearer during an outage. Authorized individual WAV downloads are temporary S3 bearer links valid for 60 seconds. Files already delivered cannot be recalled. WAV playback and CSV/PDF report delivery use the authorized Streamlit connection.

The operator must approve disclosures, contact and grievance handling, retention, deletion, backup recovery, access scope, consent language and any use involving minors before enrolling people. Review the applicable commencement dates and obligations with the operator. The product does not assert legal compliance. [MeitY notifications and rules](https://www.meity.gov.in/documents/act-and-policies/digital-personal-data-protection-rules-2025-gDOxUjMtQWa?pageTitle=Digital-Personal-Data-Protection-Rules-2025)


Optional `policy.retention_options_days` lists the actual day counts approved by the operator. Activation chooses the shortest approved period by default. Super administrators may select another published period for future takes. Each new recording stores its expiry. PostgreSQL prevents new user and staff playback after expiry. Run the operator reconcile command on a scheduled worker to complete private-object deletion. Database and bucket backup windows follow the configured providers. Existing recordings keep the consent and expiry that applied when saved.

To invite a verified Google account without immediately assigning privileges, choose **Invite administrator** under Administrator Management. The invitation is delivered in-app at `/?page=admin-login`, bound to the account ID and valid for 48 hours. No email is sent.
