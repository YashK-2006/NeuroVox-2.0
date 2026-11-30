# Privacy & Recordings

{operator} operates this workspace. Contact {contact} for privacy questions and account-management requests. Effective {effective}, version {version}.

Google verifies your sign-in. Streamlit receives identity claims and sets an identity cookie. NeuroVox uses Google's issuer and subject to recognize returning users. On profile creation it stores those identifiers, your verified email, display name, timestamps, account status and the documents you accepted. A display name can be edited in Profile. Administrators are assigned separately by the operator.

During analysis, audio and calculated values travel to the Streamlit server. Recording begins only after you request microphone access. Clearing the take or ending the session releases the app’s references. A page reload can lose an unsaved take.

A saved test stores the original validated WAV in private object storage. PostgreSQL stores the recording title, owner, source, timestamps, duration, sample rate, file digest, quality outcome, applicable sample boundaries and processing settings, model output and measured values, including unavailable values. The passage score uses connected speech. Its highlighted excerpt is for inspection.

You can reopen, compare, rename and delete your saved takes. Authorized administrators can browse and listen to every saved take for quality review and support. The service records the administrator, recording ID, action, time and outcome of access requests. A playback authorization does not establish how much anyone listened. Only data already delivered to an authorized browser can remain there after deletion, sign-out or role revocation. Personal audio stays outside model training.

{retention_statement} You may delete a recording sooner or submit a deletion request. Deletion hides the take immediately after the database commits, then removes the private object and analysis. Failed cleanup is retried by the operator. Account and consent history persist until separately managed by the operator. Audit retention: {audit_retention}. Provider backups and restoration handling: {backups}. Backup copies may outlive active deletion. These services process your information: Google, Streamlit Community Cloud, the configured PostgreSQL host and Amazon S3.

A deleted take leaves an internal account and save-operation identifier so that retrying the original Save cannot restore it. Administrator audit events retain internal identifiers according to the audit schedule above. Contact the operator to request account closure or a review of retained information.

The designated reviewer signs in separately with an application password and a non-SMS authenticator.

Your profile, optional medical history and versioned symptom responses are stored in PostgreSQL for screening and review after you consent. Selecting “Start a saved voice test” and agreeing authorizes storage of each completed test in that session, including quality failures. If saving fails, an incomplete record may remain pending recovery. Authorized patient reviewers may inspect these records, document follow-up and address your correction, access or deletion requests. Reports describe research outputs. Staff roles control each individual WAV download, identifiable report and deletion. Download links expire after 60 seconds. A file already delivered cannot be recalled. Prior recording consents that did not disclose downloads do not authorize an individual WAV download. Profile and symptom information are excluded from model training.
