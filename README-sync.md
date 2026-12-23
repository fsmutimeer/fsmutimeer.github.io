# Instagram photo sync — setup

The Photos page reads `public/photos/<year>.json`. A scheduled GitHub Actions
workflow (`.github/workflows/sync-instagram.yml`, daily) refreshes it from
Instagram via the official Graph API and commits only when something
changed, which triggers the existing GitHub Pages deploy. Without the
secret below, the workflow is a graceful no-op.

## One-time setup

1. In the Instagram app: Settings → Account type → switch **@fsmutimeer**
   to a **Business** or **Creator** account.
2. At <https://developers.facebook.com/apps> create an app (type:
   Business), add the **Instagram** product, and set up
   "Instagram API with Instagram Login".
3. Add your Instagram account as a tester/admin, approve the invite in
   Instagram (Settings → Apps and websites), then generate a
   **long-lived access token** for the account in the app dashboard
   (Instagram → API setup with Instagram login → Generate token).
   Long-lived tokens last ~60 days; the sync script refreshes on each
   run.
4. In this repo: Settings → Secrets and variables → Actions → add
   `INSTAGRAM_ACCESS_TOKEN` with that token. Optionally add
   `INSTAGRAM_USER_ID` if you use a numeric user id instead of `me`.
5. Optional, for automatic token persistence across refreshes: create a
   fine-grained PAT limited to this repo with **Secrets: write** and add
   it as `GH_SECRETS_TOKEN`. Without it, re-paste a fresh token into
   `INSTAGRAM_ACCESS_TOKEN` before it expires (~60 days).
6. Run it once manually: Actions → "Sync Instagram photos" → Run
   workflow, and check the commit / Photos page.

Never paste the token in chat, issues, or code — only in GitHub secrets.
