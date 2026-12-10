# 🌱 IntelliFarms API

Available at: https://dabackend-c8fcgxdhdyfff7am.canadacentral-01.azurewebsites.net/

This project is a FastAPI-based backend designed for digital agriculture platforms.
It integrates soil monitoring, crop advisory, farm management, image analysis, and WhatsApp-based farmer communication using Google Gemini, Meta's direct WhatsApp Cloud API, and Azure services.

## New-machine setup: complete IntelliFarms workspace

This is the canonical cross-repository setup and acceptance-testing guide.
Commands below use **Windows PowerShell** and a sample workspace at
`C:\dev\IntelliFarms`. Run commands from the directory shown. Use a separate
terminal for each long-running server; environment variables set in one terminal
do not automatically apply to another.

Quick navigation: [prerequisites](#1-install-prerequisites),
[clone](#2-authenticate-and-clone),
[automated checks](#3-run-checks-without-production-credentials),
[development services](#4-prepare-isolated-development-services),
[backend configuration](#5-configure-the-local-backend),
[API and worker](#6-start-the-local-api-and-optional-worker),
[portal](#7-start-the-portal-against-your-local-api),
[mobile apps/devices](#8-start-both-mobile-apps),
[WhatsApp](#9-development-whatsapp-setup-and-tests),
[acceptance checklist](#10-end-to-end-acceptance-checklist),
[KROM website](#11-optional-krom-corporate-website),
[signed builds](#12-signed-androidiphone-builds),
[troubleshooting](#13-troubleshooting),
[production and daily workflow](#14-production-references-and-safe-daily-workflow).

### Repositories, branches and responsibilities

| Repository | Branch for the published baseline | Purpose |
| --- | --- | --- |
| [Ruts/DA_Backend](https://github.com/Ruts/DA_Backend) | `main` | FastAPI, mobile advice/photos, accounts, stations, WhatsApp webhook and worker |
| [Ruts/dafrontend](https://github.com/Ruts/dafrontend) | `main` | Public landing page, farmer portal and administrator/staff portal |
| [Ruts/digital-agronomist-farmer](https://github.com/Ruts/digital-agronomist-farmer) | `main` | IntelliFarms farmer app for Android/iPhone and browser preview |
| [Ruts/digital-agronomist-staff](https://github.com/Ruts/digital-agronomist-staff) | `main` | IntelliFarms Staff app for administrators/station agronomists |
| [KROM-SYSTEMS/krom-web](https://github.com/KROM-SYSTEMS/krom-web) | **`main`** | Optional corporate website, privacy, terms and data-deletion pages |

Repository names, API hosts, deep-link schemes and native bundle identifiers
retain their original names deliberately. The public brand is **IntelliFarms by
KROM**, with the approved barn/silo, leaves and connected-roots logo.
Do not rename technical identifiers merely to set up a new machine.
KROM's default branch is `develop`; clone `main` explicitly to reproduce its
production baseline without bringing in unrelated development changes.

### Choose the testing level before configuring credentials

| Level | Requirements | What it proves |
| --- | --- | --- |
| Offline-provider regression tests | Python/Node dependencies; no Azure/Meta credentials | Backend logic with fake storage and mocked providers; mobile domain rules and compilation |
| Local integrated development | Separate development Cosmos/Blob resources, Gemini key, development accounts; development Meta setup for WhatsApp | Local UI/API persistence, images, permissions and external integrations |
| Deliberate production smoke test | Authorized production test accounts and explicit permission | Actual live service behavior; real messages, AI calls and data changes may incur costs |

**A successful clone/build does not provision infrastructure, create users,
transfer credentials, verify message delivery or produce signed mobile apps.**
There is currently no complete one-command offline stack or infrastructure
provisioning script. Tests provide fake providers, not a persistent development
database or reusable local login service.

**Never start a second worker against production.** A local worker pointed at
the production database can send real messages and interfere with ordering.
Do not redirect the live webhook, re-register the service number or copy real
farmer data into a development environment.

### 1. Install prerequisites

Install Git, GitHub CLI, **Node.js 24**, and **Python 3.11**. VS Code is optional.
Node 24 is the mobile CI baseline; Python 3.11 is the backend CI/hosting baseline.
Install Android Studio only if you need an emulator/native Android tooling.
Install Azure CLI only if you will administer authorized development resources;
it is not needed for mocked tests or frontend builds.

Open a new PowerShell terminal and verify:

```powershell
git --version
gh --version
node --version
npm --version
py -3.11 --version
```

Windows cannot run Xcode or the iOS Simulator. Use a physical iPhone with a
compatible Expo client, a Mac for simulator testing, or EAS cloud builds.
The mobile repositories currently use Expo SDK 58: do not assume any installed
Expo Go version supports that SDK.

### 2. Authenticate and clone

The repositories are private. Your GitHub account must have access to `Ruts`'s
repositories and, for the optional website, the `KROM-SYSTEMS` organization.
On a personal new machine, authenticate and configure Git credentials:

```powershell
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
gh auth status

New-Item -ItemType Directory -Force C:\dev\IntelliFarms | Out-Null
Set-Location C:\dev\IntelliFarms

gh repo clone Ruts/DA_Backend -- --branch main
gh repo clone Ruts/dafrontend -- --branch main
gh repo clone Ruts/digital-agronomist-farmer -- --branch main
gh repo clone Ruts/digital-agronomist-staff -- --branch main

# Optional; requires separate organization access.
gh repo clone KROM-SYSTEMS/krom-web -- --branch main
```

On a shared workstation, coordinate credential changes rather than replacing
someone else's authentication. A "Repository not found" error for a private repo
often means the active account lacks access; it does not mean the repo is gone.

Expected directories:

```text
C:\dev\IntelliFarms
  DA_Backend
  dafrontend
  digital-agronomist-farmer
  digital-agronomist-staff
  krom-web                    (optional)
```

Use `npm ci` with committed lockfiles. Do not copy `node_modules`, Python virtual
environments, cached credentials or generated build output from another machine.
Do not run `npm audit fix --force` as an installation step.

### 3. Run checks without production credentials

Backend:

```powershell
Set-Location C:\dev\IntelliFarms\DA_Backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest -v `
  test_farmer_service `
  test_admin_service `
  test_station_service `
  test_conversation_history `
  test_mobile_api
```

The documented baseline has **77 tests**. All must pass; the count can increase
as tests are added. They mock Azure/Meta/AI and do not register a phone number or
send real messages. Calling the virtual environment's Python directly avoids
PowerShell script-activation policy changes.

Portal:

```powershell
Set-Location C:\dev\IntelliFarms\dafrontend
npm ci
npm run build
```

Run the following separately in each mobile repository:

```powershell
Set-Location C:\dev\IntelliFarms\digital-agronomist-farmer
# Repeat from C:\dev\IntelliFarms\digital-agronomist-staff afterward.
npm ci
npm run typecheck
npm run lint
npm test
npx expo-doctor
npx expo export --platform all
```

The baseline mobile domain suites contain two farmer tests and three staff tests.
Exports should complete for Android, iOS and web. Exporting bundles does **not**
create an APK/IPA, perform signing or validate a physical device.
See the troubleshooting section if Expo's online package metadata is unavailable.

### 4. Prepare isolated development services

Obtain development secrets through your approved password manager/secret store,
not Git, chat, screenshots or a copied production `.env`. Use separate Azure
resources or a deliberately isolated development database/storage account,
separate JWT secrets, synthetic users and a development WhatsApp number.
Limit cloud/network access to authorized operators.

The API references these Cosmos container names (case-sensitive):

```text
users
farms
harvests
environments
GridImages
soil_monitors
chats
whatsapp_jobs
whatsapp_interactions
```

The API does not automatically create these containers. Have the resource owner
provide an approved development schema matching the existing partition paths
and indexing policies. Do not invent partition paths for legacy containers.
Known queue/archive requirements:

| Container | Partition key | TTL |
| --- | --- | --- |
| `whatsapp_jobs` | `/owner` | Default `-1`, permitting individual completed-job TTLs |
| `whatsapp_interactions` | `/owner` | No automatic TTL; shared retained conversation archive |

Blob containers are `grid-images`, `user-images` and `mobile-crop-images`.
**`mobile-crop-images` must not permit anonymous public access.** Mobile crop
photos are returned through authenticated API routes after ownership/station
checks; do not make storage public to fix a preview error.

### 5. Configure the local backend

Create `C:\dev\IntelliFarms\DA_Backend\.env` privately:

```dotenv
AZURE_ENVIRONMENT=development
COSMOS_ENDPOINT=<development Cosmos endpoint>
COSMOS_KEY=<development Cosmos key>
DATABASE_NAME=<development database name>
AZURE_STORAGE_CONNECTION_STRING=<development Blob connection string>
GOOGLE_API_KEY=<development Gemini key>
GEMINI_MODEL=gemini-3.5-flash-lite
TOKEN_SECRET_KEY=<unique random development secret>
TOKEN_ALGORITHM=HS256
PORTAL_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:8081,http://127.0.0.1:8081,http://localhost:8082,http://127.0.0.1:8082

# Development WhatsApp integration only:
WHATSAPP_BUSINESS_NUMBER=<international digits without plus>
META_PHONE_NUMBER_ID=<development phone-number ID>
META_WABA_ID=<development WhatsApp account ID>
META_GRAPH_VERSION=v25.0
META_ACCESS_TOKEN=<development system-user token>
META_APP_SECRET=<development Meta app secret>
META_VERIFY_TOKEN=<private development webhook verification value>
```

The model/version shown is the deployed code baseline, not a promise of future
provider availability. Verify supported model/API versions using synthetic test
input before changing them. Do not fix missing-model errors by guessing IDs.
Existing process environment variables override dotenv values: check for stale
shell settings if the API connects to the wrong resources.
`AZURE_ENVIRONMENT=production` skips loading `.env`.

Additional settings by feature:

| Settings | Used for |
| --- | --- |
| `ADMIN_BOOTSTRAP_EMAIL`, `ADMIN_BOOTSTRAP_PASSWORD_HASH` | Create the missing first administrator in a new development database |
| `META_WEATHER_TEMPLATE_EN`, `META_WEATHER_TEMPLATE_SW` | Approved forecast templates; weather delivery uses WhatsApp |
| `META_LOGIN_TEMPLATE`, `META_LOGIN_LANGUAGE` | Optional approved authentication template; otherwise use `LOGIN` in WhatsApp |
| `DA_FARM_IMAGES_KEY`, `IMAGE_STORAGE_URL`, `USER_IMAGE_STORAGE_URL` | Legacy image/SAS features; use development storage values |
| `ROLE_PROMPT`, `IMAGE_ANALYSIS_PROMPTS`, `SOIL_MONITORING_PROMPTS`, `RECOMMENDATION_PROMPS`, `SUMMARIZE`, `PREDICT` | Legacy analysis prompt configuration; preserve the existing `RECOMMENDATION_PROMPS` spelling |
| `STAFF_PHONES` | Legacy staff identity allowlist; not a station-permission bypass |
| `ENABLE_EXPERIMENTAL_YIELD` | Leave unset/disabled; missing model/data dependencies are not needed for ordinary advice |

#### First development administrator

Generate a password hash without putting a password into command history:

```powershell
Set-Location C:\dev\IntelliFarms\DA_Backend
.\.venv\Scripts\python.exe -c "from getpass import getpass; from admin_service import password_hash; print(password_hash(getpass('Temporary development admin password: ')))"
```

Treat the resulting hash as sensitive. Set it privately as
`ADMIN_BOOTSTRAP_PASSWORD_HASH`, with `ADMIN_BOOTSTRAP_EMAIL` set to your controlled
development admin email. Start the API, sign in through the admin/staff login,
and choose a different password of at least 12 characters when prompted.
Remove the bootstrap settings after the initial account exists and restart.
They do not reset an existing account's password. Administrators create/reset
other staff accounts and assign station agronomists to active stations.
Do not use the test suite's synthetic credentials against a running environment.

### 6. Start the local API and optional worker

API terminal:

```powershell
Set-Location C:\dev\IntelliFarms\DA_Backend
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Readiness check in a second terminal:

```powershell
$schema = Invoke-RestMethod http://127.0.0.1:8000/openapi.json
$schema.info.title
$schema.paths.PSObject.Properties.Name | Where-Object { $_ -like '/mobile/*' }
```

Expected title: `IntelliFarms API`. Mobile message, staff reply and photo routes
must be present. Interactive documentation: `http://127.0.0.1:8000/docs`.
OpenAPI readiness proves that the application imported; exercise authenticated
records/photos to verify storage and provider credentials.

Only if WhatsApp jobs/forecasts are needed, open one additional worker terminal:

```powershell
Set-Location C:\dev\IntelliFarms\DA_Backend
.\.venv\Scripts\python.exe -m uvicorn worker_app:app --host 127.0.0.1 --port 8001 --workers 1
```

Verify:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Start-Sleep -Seconds 7
Invoke-RestMethod http://127.0.0.1:8001/health
```

Expect `status=running` and an advancing `lastTick` after successful ticks.
Idle polling waits five seconds between ticks; slow work can extend the interval.
The API process alone does not consume queued WhatsApp messages.
Do not also run `python whatsapp_worker.py`, and do not enable worker reload or
multiple replicas against the same environment. Stop local servers with Ctrl+C
when finished.

### 7. Start the portal against your local API

Create `dafrontend\.env.development.local`:

```dotenv
VITE_API_BASE=http://127.0.0.1:8000
```

Then:

```powershell
Set-Location C:\dev\IntelliFarms\dafrontend
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open `http://127.0.0.1:5173`. Farmer and admin/staff login are separate tabs.
Farmer account creation still starts through WhatsApp; `/create-account`
intentionally returns registration instructions instead of creating an account.

Vite's development and production modes use different environment files.
The committed `.env.production` points to the live API. To test a production
build safely, create `.env.production.local` with the development API URL
before `npm run build`, then use `npm run preview -- --port 4173`.
Add the preview origin to the development backend's `PORTAL_ORIGINS` and restart
the backend. Never assume a built preview uses the same API as `npm run dev`.

### 8. Start both mobile apps

Both apps default to the **live production API** if no override exists.
Copying `.env.example` alone retains that live address. Edit `.env.local` in
**each** repository to use your chosen development endpoint:

```dotenv
EXPO_PUBLIC_API_URL=http://127.0.0.1:8000
```

Browser previews, in separate terminals:

```powershell
Set-Location C:\dev\IntelliFarms\digital-agronomist-farmer
npm start -- --web --port 8081
```

```powershell
Set-Location C:\dev\IntelliFarms\digital-agronomist-staff
npm start -- --web --port 8082
```

Open `http://localhost:8081` and `http://localhost:8082`. Check the browser network
panel to confirm API requests go to development, not the live hostname.
Restart Expo after environment changes; use `npm start -- --clear` if its cache
still contains old values. Browser authentication is memory-only; a full reload
can require signing in again. Native tokens are stored using SecureStore.

#### Physical phones and emulators

Use `ipconfig` to find the development computer's LAN IPv4 address. For example,
set `EXPO_PUBLIC_API_URL=http://192.168.1.50:8000` in each app, replacing that
example address with the actual address. Keep API `--host 0.0.0.0`, then run:

```powershell
# Farmer terminal:
npm start -- --lan --port 8081
# Staff terminal, from its repository:
npm start -- --lan --port 8082
```

Scan each terminal's QR code using an SDK-compatible Expo client.
Use the same private network; allow only needed development ports on private
firewall profiles. Do not expose an unauthenticated development server to the
public internet. The Android emulator generally reaches the computer through
`http://10.0.2.2:8000`; a phone's `127.0.0.1` refers to itself.
Expo tunneling does not automatically tunnel the separate backend.

For browser previews served at a LAN hostname/IP, add those **exact UI origins**
to the development API's `PORTAL_ORIGINS`; native requests do not use browser
CORS. Do not use wildcard credentialed CORS to hide a configuration error.
Local HTTP is for compatible development clients only. If a device blocks it,
use a trusted HTTPS development endpoint rather than weakening release security.
The mobile code requires HTTPS for production bundles.

### 9. Development WhatsApp setup and tests

For a new isolated integration, configure a development Meta app/number and a
public HTTPS callback ending in `/whatsapp/webhook`, backed by your development
API. Meta cannot call `localhost`. Use an approved HTTPS tunnel or development
deployment with the correct signature secret and verify token.
Do not point the real service webhook at a laptop.

With authorized development settings, this is a read-only identity check:

```powershell
Set-Location C:\dev\IntelliFarms\DA_Backend
.\.venv\Scripts\python.exe meta_setup.py check
```

`meta_setup.py register` and `subscribe` are **real external writes**, not routine
new-machine setup checks. Do not run them for an already-working live number.
See the detailed Meta onboarding and template instructions below if provisioning
a genuinely new development number.

Use a controlled test phone to complete consent, language, farm setup and
registration. Farmer portal/mobile login uses WhatsApp codes: request a code or
send `LOGIN` to the development service and enter that fresh code.
Staff login is email/password and does not depend on WhatsApp activation.
There is no shipped local bypass code or pre-seeded persistent farmer login.

### 10. End-to-end acceptance checklist

Use disposable development records, not another farmer's account. Verify after
refresh or a fresh login so an optimistic UI update is not mistaken for persistence.

| Area | Action | Expected evidence |
| --- | --- | --- |
| Branding | Open landing/login/farmer/admin surfaces and both apps | Approved barn/silo mark; no concept heading; readable at 320px and 390px |
| Readiness | Fetch OpenAPI and worker health | `IntelliFarms API`; expected mobile paths; healthy advancing worker tick |
| Farmer sign-in | Complete WhatsApp registration and enter a fresh login code | Correct profile; invalid/expired code is rejected |
| Identity aliases | Use a controlled Kenyan test number in local/international forms | Same account, not duplicate histories |
| Farm records | Add/edit a farm and choose a primary farm | Saved values persist; station follows applicable coverage rules |
| Farm archive | Archive and restore a disposable farm | Active lists update, data retained; primary-farm rules enforced |
| Direct text advice | Ask a farm question in the farmer mobile app | Saved farm-scoped question/answer; no WhatsApp send for that direct advice |
| Crop photo | Submit a valid JPEG/PNG/WebP under 5 MB | Photo actually loads after refresh; advice states uncertainty |
| History | Open recent conversation; scroll upward; send from another client | Latest messages appear; older paging works without duplicates |
| Staff password gate | Sign in with a temporary password | Must change password before accessing farmer data |
| Station scope | Use staff assigned to station A | Only assigned farmers accessible; cross-station direct requests denied |
| Takeover | Pause automation and send an in-app staff reply | Farmer sees reply in shared history; no Meta message for in-app reply |
| WhatsApp reply | Send a deliberate staff WhatsApp reply during the permitted window | Accepted/send status retained; distinguish acceptance from delivery |
| Services | Disable/restrict chat, reports or drones using a global admin | Farmer visibility and API eligibility agree by farm/location |
| Weather | Opt in; change daily/alternate/weekly; opt out using `STOP` | Preferences persist; development templates deliver only when due/allowed |
| Access control | Request protected routes/photos without a token | 401/403; no anonymous mobile-photo access |
| Session revocation | Disable/reset a disposable staff account | Previous session is rejected on subsequent protected requests |

When checking direct advice versus WhatsApp delivery, do not infer success solely
from an HTTP 200 or an image placeholder. Inspect actual rendered photos,
persistent history, station scope and sender/delivery state.
AI calls, cloud storage and real messaging can incur charges.

### 11. Optional KROM corporate website

The website's own README documents its public EmailJS, CAPTCHA and Firebase
configuration names. Install/build/run:

```powershell
Set-Location C:\dev\IntelliFarms\krom-web
npm ci
npm run build
npm run dev -- --port 5174 --strictPort
```

Visit `/privacy-policy`, `/terms-of-service` and `/data-deletion`.
They should mention IntelliFarms. To validate prerendered production serving,
stop the development server and run `npm start`, then open `http://localhost:3000`.
A missing route should return 404, and policy HTML should contain its text before
JavaScript runs. A build passing does not prove email delivery, CAPTCHA, analytics
or form integration. Use test recipients and development provider projects.

### 12. Signed Android/iPhone builds

Use the intended Expo account, not a personal throwaway account. From each mobile
repository, check existing project ownership before linking:

```powershell
npx eas-cli@latest login
npx eas-cli@latest whoami
npx eas-cli@latest project:info
# Only for a project not yet linked; do not create a duplicate existing project:
npx eas-cli@latest init

npx eas-cli@latest build --profile preview --platform android
npx eas-cli@latest build --profile production --platform ios
```

The preview Android profile creates an internal APK. The production iOS profile
needs appropriate Apple signing/distribution access. The `simulator` profile is
for an iOS Simulator on a Mac, not an installable physical-iPhone build.
Google Play distribution requires the appropriate Google developer account.
EAS builds may incur charges. Configure and verify the HTTPS API URL in the
build environment before starting a release build: local `.env.local` should
not be assumed to transfer to the remote builder.

Keep the existing identifiers:

| App | Display name | Android package / iOS bundle identifier |
| --- | --- | --- |
| Farmer | IntelliFarms | `com.kromsystems.digitalagronomist.farmer` |
| Staff | IntelliFarms Staff | `com.kromsystems.digitalagronomist.staff` |

New launcher icons and native permission/display-name changes require a newly
built app package. A Git push or JavaScript export does not update installed
binaries or submit a store release. Keep signing credentials in the approved
Expo/platform credential stores, never Git.

### 13. Troubleshooting

| Symptom | Check/action |
| --- | --- |
| Private repo cannot be cloned | `gh auth status`; confirm selected account and organization/repository access |
| Wrong Python or missing imports | Use `.\.venv\Scripts\python.exe`; install `requirements-dev.txt` into that environment |
| `.env` seems ignored | Run from repo root; check existing process variables and `AZURE_ENVIRONMENT`; restart API |
| API fails before OpenAPI | Check development Cosmos/Blob connection values and network access; tests passing is not proof of live credentials |
| Portal suddenly touches production | Check Vite mode and `.env.production.local`; inspect Network requests; rebuild after changes |
| Mobile app touches production | Set `EXPO_PUBLIC_API_URL` in each app; `.env.example` contains the live URL; restart Metro |
| Browser CORS failure | Match UI origin including scheme/host/port in `PORTAL_ORIGINS`; restart API |
| Phone cannot reach API | Use computer LAN IP, same network, API `0.0.0.0` and private firewall rules; no phone `localhost` |
| Port already in use | Use `Get-NetTCPConnection -LocalPort 8000 -State Listen`; identify owner; stop only your own server or choose another port and update config |
| Farmer has no login code | Complete WhatsApp registration; use development Meta credentials and a fresh `LOGIN`; staff credentials do not authenticate a farmer |
| Staff list is empty/access denied | Check password-change gate, role, active station assignment, farm coordinates and coverage |
| No incoming WhatsApp reply | Check development HTTPS webhook/signature settings, worker health, durable job status, model availability and permitted reply window |
| Photo is blank | Inspect authenticated photo request and actual image load; keep `mobile-crop-images` private |
| Weather does not arrive | Check explicit consent, coordinates, enabled service, takeover, due time/timezone and approved development templates |
| Advice request timed out | Refresh history and inspect the original request; do not send a new duplicate blindly |
| Expo client incompatible | Use an SDK-58-compatible client or deliberately provision a supported development build |
| Expo metadata recommends unavailable patches | Verify registry/package availability; do not blindly upgrade or change lockfiles |
| npm registry 429/TLS error | Retry later or ask the network/registry administrator; do not disable certificate validation |

If Expo's online metadata is unavailable/inconsistent, this diagnostic uses the
installed SDK metadata:

```powershell
$env:EXPO_OFFLINE = '1'
npx expo-doctor
Remove-Item Env:\EXPO_OFFLINE
```

An offline doctor check is not an authoritative fresh dependency security audit.
Do not globally change registries or authentication to bypass a corporate proxy.
Do not install packages until an actual missing-dependency error or intentional
manifest change requires it.

### 14. Production references and safe daily workflow

These are references, not default targets for destructive integration tests:

| Service | Address |
| --- | --- |
| Public portal | https://blue-ground-0d23b180f.1.azurestaticapps.net |
| API | https://dabackend-c8fcgxdhdyfff7am.canadacentral-01.azurewebsites.net |
| Worker health | https://dabackend-whatsapp-worker.azurewebsites.net/health |
| Privacy | https://www.kromsystems.com/privacy-policy |
| Terms | https://www.kromsystems.com/terms-of-service |
| Deletion instructions | https://www.kromsystems.com/data-deletion |

Obtain current DNS/custom-domain and Meta display-name status from the operator;
do not assume an old setup note means a binding or name change is complete.
Live profile photos, approved WhatsApp display names, Git repository names and
mobile app names are separate settings.

Before daily work in each repo:

```powershell
git status --short
git pull --ff-only
git switch -c your-topic-branch
```

Resolve existing work before pulling if necessary; never use force resets to
discard someone else's changes. After an intentional dependency change, refresh
dependencies with the appropriate package manager. Stage explicit source files,
review `git diff --cached`, then commit/push the topic branch and review CI.
Pushing `main` can trigger real deployments: backend CI deploys the API and
single worker; portal CI deploys the website; mobile CI validates exports but
does not publish app stores; KROM production publication is through `main`.

**Never commit `.env`, passwords, tokens, signing keys, customer data, `.venv`,
`__pycache__`, `node_modules` or generated build artifacts.**
Check `git status` carefully: not every repository ignores every generated path.
`VITE_*` and `EXPO_PUBLIC_*` are bundled public values, never secret storage.
Document-only edits need no application build unless repository documentation
checks require one; behavior changes should run the relevant checks above.

## WhatsApp-first service

Farmers start by messaging the service number. Guided registration captures consent,
English/Kiswahili, name, farm name, location pin (optional until weather is enabled),
crop, acres and planting date. Returning farmers can ask questions or send photos
with captions. Advice uses their selected farm and its recent chat history, with
uncertainty and referral guidance rather than a confirmed diagnosis.

Commands: `HELP`, `LOGIN`, `FARMS`, `FARM 1`, `ADD FARM`, `WEATHER`,
`WEATHER NOW`, `WEATHER DAILY 07:00`, `WEATHER ALTERNATE 07:00`,
`WEATHER WEEKLY MON 07:00`, and `STOP`.

The portal's **Profile & Weather** page edits the same profile and farm records.
Staff can look up a farmer by phone using a managed staff/admin account, or when their
own verified phone is explicitly listed in server-side `STAFF_PHONES`.
Profile names displayed in an existing JWT/sidebar refresh on the next login.

### Staff conversation inbox

The portal's **Staff Inbox** is restricted to managed staff/admin accounts and phones
in server-side `STAFF_PHONES`.
It shows all captured WhatsApp inbound/outbound interactions (including onboarding,
photo captions and weather), with phone filtering, pagination and authenticated photo
viewing. Login codes are redacted; `accepted` means accepted by Meta, not delivered.
The **Advice / portal history** source exposes existing stored advice conversations.
New WhatsApp auditing starts at this deployment; it cannot reconstruct old messages
that were never stored. Meta can expire media, so old photo previews may be unavailable.

Select a farmer using **Open conversation** or search by their phone. **Take over:
pause AI & weather** stops automatic replies and scheduled forecasts for that farmer
until an authorised staff member selects **Resume AI & weather**. Other farmers are
unaffected. Incoming texts, photos and captions continue to appear; the inbox refreshes
every 15 seconds during takeover. `STOP` still unsubscribes from weather, without an
automatic reply during takeover. Registration and other chat commands also pause.
Resuming does not re-send old questions or drafts; opted-in forecasts continue on the
next worker tick if due, without replaying missed forecasts. A send already in progress
at the moment of takeover/resume cannot be recalled.

During takeover, staff can send free-text replies from the same IntelliFarms
WhatsApp number. Staff identity, takeover/resume actions and send outcomes are recorded
in the interaction archive; staff identity is internal, so sign a reply when appropriate.
Corrections are new messages, not edits or deletions of messages already sent.
Accepted staff replies and farmer messages received during takeover are also retained
in the selected farm's recent advice context, so resumed AI can see the conversation.
Free-text sending requires an incoming farmer message within the last 24 hours.
Outside that window, ask the farmer to message first or arrange an approved Meta
contact template. Sending proactive contact templates is not implemented in the inbox.
Weather template approval does not grant permission to use weather templates for outreach.
Meta sender credentials must be configured before real staff messaging works.

Staff sends use a unique request ID. Retrying/checking the same request never submits
it to Meta twice. `accepted` is not proof of delivery. If a timeout or interrupted
request leaves `sending` or `delivery_unknown`, check Meta before composing another
message; **Check previous send** checks the original attempt without resending it.
Do not refresh and resubmit the same text as a new request to work around that guard.
Changes use optimistic concurrency: refresh if another staff member changes controls.

Create **`whatsapp_interactions`**, partition **`/owner`**, default indexing, no TTL.
Unlike the short-lived job queue, this is the staff interaction archive. Apply the
project's retention/deletion policy to it before the pilot. Do not grant Cosmos access
to ordinary users. Staff permissions are enforced server-side on every request.

### Administration portal

The login screen has separate **Farmer login** and **Admin / staff login** tabs.
Email/password accounts do not depend on WhatsApp activation. Administrators can
create, list, edit and delete/archive staff and farmer accounts. Staff can view the
activity dashboard and use the conversation inbox, but cannot administer accounts.
Farmer login and WhatsApp registration remain unchanged.

Configure `ADMIN_BOOTSTRAP_EMAIL` and `ADMIN_BOOTSTRAP_PASSWORD_HASH` on the API host.
Generate the latter with `admin_service.password_hash()` from a privately supplied
password; never put the password or hash in source control or frontend settings.
The first successful sign-in requires a different password of at least 12 characters
before farmer information is accessible. Newly created and reset staff passwords
have the same requirement. The bootstrap settings only create a missing initial
account: changing them never resets an existing administrator's password. Remove
the bootstrap settings after the initial account exists.

Passwords use salted PBKDF2-SHA256 with 600,000 iterations. Login attempts are limited
per email and client IP using ETag-protected records shared by all API workers.
Password changes, resets, disabling and archiving revoke previous staff sessions.
Every managed session rechecks the account's status and role. The initial
administrator cannot be archived or demoted. Use Change password for your own
account; administrators can reset another staff account's temporary password.

Managed accounts and login counters share the existing `users` container, without
a `phoneNumber` property (Cosmos's undefined partition-key value); they are never
treated as farmer records. Farmer records retain their existing partition keys.
The dashboard reports account/farm totals, incoming/outgoing activity, weather
subscriptions, seven calendar days of incoming messages (UTC), and recent activity
metadata. It does not expose message bodies or login codes in activity previews.

**Delete is recoverable archiving**, not permanent data erasure. It revokes access
and retains farms, conversations and audit history. Farmer archiving also cancels
AI/weather automation and invalidates login codes and existing portal sessions.
Edit an archived account and enable Active to restore it. A restored farmer remains
in staff takeover until staff explicitly resume AI & weather. Admin-created farmer
records do not imply consent: the farmer must still message WhatsApp and complete
the consent/registration flow. Phone numbers and staff email identities are immutable;
create the correct account instead of transferring an existing identity's history.
Use a separate, reviewed retention/erasure procedure when permanent deletion is needed.

For WhatsApp phone-app viewing, Meta supports **Business App coexistence** through its
[Embedded Signup flow](https://developers.facebook.com/documentation/business-messaging/whatsapp/embedded-signup/onboarding-business-app-users).
This is not ordinary linked-device access for a Cloud-API-only number. Meta requires
a Solution Partner/Tech Provider integration and additional history/echo webhooks.
Those coexistence webhooks and human-agent handoff are not implemented here.
If phone-app viewing is essential, arrange coexistence eligibility/onboarding **before**
registering the new number as API-only. Do not independently register that API-only
number in the Business app. The direct Meta API plus staff portal is the supported path.

### Register the new number directly with Meta

1. Follow [Meta's Cloud API setup](https://developers.facebook.com/docs/whatsapp/cloud-api/get-started):
   create a Meta developer app with the WhatsApp use case and connect a business
   portfolio and WhatsApp Business Account. Complete Meta's applicable verification,
   publishing and payment requirements. Meta messaging fees still apply; Twilio is not used.
2. In WhatsApp Manager, add the new number and verify ownership by SMS or voice.
   The SIM must receive the verification code. Do not register it in the ordinary
   WhatsApp app first. Copy its **phone-number ID** and **WABA ID**, not just the
   human-readable phone number.
3. Generate a system-user access token, assign the app and WhatsApp account assets,
   and grant `whatsapp_business_messaging` and `whatsapp_business_management`
   (plus business-management permissions if required by Meta's setup).
   Store tokens and the app secret in deployment secrets, never Git or chat.
4. Configure the settings below. Use an API version supported by your app.
   Run `python meta_setup.py check` to verify the configured phone-number ID
   actually belongs to the intended service number.
5. To register the verified number, temporarily set `META_REGISTRATION_PIN` to a
   six-digit two-step-verification PIN, then run `python meta_setup.py register`.
   Keep the PIN in a password manager and remove it from the shell environment.
   Registration is a real external write; run it deliberately, not on server startup.
   See [Meta's registration requirements](https://developers.facebook.com/documentation/business-messaging/whatsapp/business-phone-numbers/registration).
6. Deploy the backend and configure Meta's callback as
   `https://<backend-host>/whatsapp/webhook`, with the configured verify token.
   Subscribe to the `messages` webhook field, then run `python meta_setup.py subscribe`
   to subscribe the app to the WABA.
7. Submit the weather template in both **English (`en`) and Swahili (`sw`)**.
   Example body: `Your requested farm weather forecast: {{1}}`.
   Include a realistic forecast as the sample variable. Meta determines template
   categorisation and approval; use the approved names in the settings below.
   Scheduled forecasts always use templates, including outside the 24-hour service window.
   Optionally approve an authentication template with a copy-code button for portal
   login; otherwise farmers send `LOGIN` in WhatsApp and enter that code in the portal.
8. Before inviting farmers, test with a controlled phone: registration, portal login,
   profile/farm editing, a text question, a captioned photo, forecast opt-in,
   a scheduled template, a schedule change and `STOP`.

### Durable jobs and forecast delivery

Create a Cosmos container named **`whatsapp_jobs`** in the existing database:
partition key **`/owner`**, default indexing enabled, and default TTL **`-1`**
(individual completed jobs expire after eight days to cover webhook redelivery). Restrict access to service operators.
Keep existing containers and their partition keys unchanged.

Run the API with `uvicorn main:app --host 0.0.0.0 --port 8000`.
Run **exactly one** separate, continuously running worker with
`python whatsapp_worker.py`, using the same environment and database. A restart-enabled,
always-on worker host is required; a local terminal or an App Service that sleeps is
not sufficient. Do not scale the worker beyond one replica: per-farmer conversation
ordering currently relies on a single consumer. Monitor worker restarts and queue age.
The existing GitHub workflow deploys both the API and the separate worker App Service;
provision and configure both hosts before enabling the webhook for real users.

An alternative worker host is a separate Linux App Service on the existing Basic plan,
with Always On enabled, a single instance, and startup command:
`python -m uvicorn worker_app:app --host 0.0.0.0 --port 8000 --workers 1`.
Use `/health` to verify its last successful polling tick. Never run this startup command
on the API app or enable a second standalone worker simultaneously.

The webhook validates Meta's HMAC signature and phone-number ID, stores each message
durably, and acknowledges it without waiting for AI. The worker waits five seconds between polling ticks.
Forecasts are off by default; enabling requires explicit consent and farm coordinates.
Frequency, local time, IANA timezone and weekly weekday are editable in the portal.
Every-two-day schedules advance by calendar days, not worker uptime. Missed forecasts
are coalesced rather than sending a backlog. Schedule changes invalidate queued jobs.

Monitor jobs with `pending`, `failed`, `sending` or `delivery_unknown` status and
Meta delivery-failure logs. Pre-send failures retry up to five times with backoff.
An earlier retrying or failed inbound job blocks that farmer's later messages to
preserve registration order; investigate failed jobs promptly. Exhausted advice
failures send an unavailability notice when permitted and finish as `failed_advice`,
retaining the failure without blocking subsequent questions. Registration failures
still block later steps. Other farmers continue.
An uncertain send is deliberately **not** retried automatically: check Meta's
message/delivery records before manually reconciling it to avoid duplicate messages.
If the worker crashes during `sending`, inspect that job the same way. This is not
an exactly-once delivery guarantee. Delivery may lag the selected minute while the
single worker handles other messages; size the pilot and monitor latency accordingly.

Forecasts use Open-Meteo's next three days of temperature and rainfall data.
Only coordinates are sent to the weather provider; farm photos go to the configured
AI provider for analysis. Open-Meteo's public endpoint is for eligible non-commercial
use; review its current terms and provision a commercial plan/endpoint before charging
for this service. WhatsApp photos are retrieved transiently; interaction records
retain the Meta media ID and caption, not an independently archived WhatsApp image.
Direct mobile crop photos are instead persisted in private `mobile-crop-images`
storage and served through authenticated routes. Establish a retention/deletion
policy covering farmer records, chats, interaction archives and stored mobile photos
before a real pilot.

Tests: `python -m pip install -r requirements-dev.txt`, then
`python -m unittest -v test_farmer_service test_admin_service test_station_service test_conversation_history test_mobile_api`. These tests use fake storage and mocked
providers; they do not register a number or send real messages.

### Stations and farmer-visible services

Global administrators use **Stations** to add physical sites with latitude,
longitude, coverage radius (kilometres) and public contact details. Station and
service configuration records use the existing users container; no new container
or partition-key migration is required. Edits use Cosmos ETags.

Assign each non-administrator staff account to one active station in **Staff**.
Existing or newly created unassigned staff have no farmer-data access until assigned.
Their own session and password endpoints remain available. Station changes revoke
staff sessions; station archiving immediately removes coverage and blocks access.
The legacy `STAFF_PHONES` allowlist does not bypass station isolation in the API.
Global administrators retain access to all stations and farmers.

Farmers choose their **primary farm** in **My farms**. Until explicitly selected,
the first farm by ID is used consistently for existing accounts. The nearest active
station covering that farm becomes the support station (distance, then station ID,
breaks overlap ties). Global administrators may override support ownership through
**Farmers**. Station staff can manage only their assigned farmers' records and
messages, including direct conversation and photo requests.

**Farmer services** controls weather, chat history, reports and drone-service
availability. Farms and profiles always remain available. Weather, chat history and
reports start enabled; drones start disabled. Optional modules can be restricted to
selected station coverage. Physical eligibility always uses each farm's actual
coordinates (or its existing polygon's centre), never a support-station override.
Unlocated farms do not qualify for location-based services. Drone availability
publishes eligible stations' contact details, not booking or flight-control features.
Disabled modules are hidden in the portal and denied by their API endpoints;
disabled weather also cancels already queued forecasts before sending.

The legacy yield model loads only when `ENABLE_EXPERIMENTAL_YIELD=true`; leave it
disabled until its missing data, optional ML dependencies and field validation are
addressed. Ordinary WhatsApp photo advice does not depend on yield prediction.

## 🚀 Features

AI-Powered Advisory

Uses the configurable `GEMINI_MODEL` for multimodal crop advice.

Farmer Communication

Direct Meta WhatsApp Cloud API for receiving and sending messages.

AI-powered chatbot for interactive farmer support.

Farm & Harvest Management

Create and manage farms.

Record harvest yields.

Track environmental data (soil moisture, pH, temperature).

Soil Monitoring

Store and query detailed soil test results.

AI-assisted interpretation of soil data.

Satellite / Drone Image Analysis

Upload and store field grid images.

Automatic SAS URL generation with Azure Blob Storage.

AI analysis combining soil + image data.

Secure Authentication

JWT-based user authentication and authorization.

WhatsApp verification for farmer accounts.

Data Storage

Azure Cosmos DB for structured farm, user, harvest, and soil monitoring data.

## 📦 Tech Stack

Framework: FastAPI

AI Model: Google Gemini

Messaging: Meta WhatsApp Cloud API

Database: Azure Cosmos DB

Storage: Azure Blob Storage

Auth: JWT (python-jose)

Image Processing: Pillow (PIL)

## Setup reference

Use the complete new-machine guide above. It replaces the former placeholder
clone URLs and legacy installation snippets. The following endpoint overview is
not a complete API specification; use the running API's `/docs` and OpenAPI.

## 📖 API Endpoints
### Authentication

POST /create-account → Returns instructions to register on WhatsApp instead.

POST /login → Farmer login.

POST /verify-code → Verify code and issue JWT.

GET /dashboard-data → Get user dashboard (JWT required).

### Farms & Harvests

POST /farms → Create a farm.

GET /farms → Get user farms.

POST /harvests → Add harvest record.

GET /harvests → List harvests.

### Soil & Environment

POST /soil-samples → Store soil sample.

GET /soil-samples → Query soil data by farm/date.

POST /environments → Add environmental data.

GET /environments → Get environmental records.

### Images

POST /grid-images → Upload multiple grid images.

GET /grid-images → Retrieve farm images (SAS URL).

### AI Chat & Analysis

POST /mobile/messages -> Authenticated direct text/photo advice with request IDs.

POST /mobile/staff/conversations/{phone}/messages -> Station-authorized in-app staff reply.

GET /mobile/photos/{chat_id} -> Authorized private mobile crop-photo retrieval.

GET /chat-history/page -> Paged shared conversation history.

POST /chat → Store authenticated farmer chat.

GET /chat-history → Retrieve the authenticated farmer's chat history.

POST /analyze-farm-day → Run AI analysis for a given farm & date.

### WhatsApp

GET /service-info → Public service number and WhatsApp entry link.

GET /whatsapp/webhook → Meta webhook verification.

POST /whatsapp/webhook → Signed Meta message ingestion.

GET /me → Own profile and server-derived staff flag.

GET/PATCH /profiles/{phone} → Own profile or authorised staff-assisted editing.

GET /profiles/{phone}/farms → Own farms or authorised staff lookup.

PATCH /profiles/{phone}/farms/{farm_id} → Edit farm details.

PUT /profiles/{phone}/weather → Opt in/out and set forecast preferences.

### Crop Yield Prediction
POST /predict -> Experimental yield prediction; disabled unless explicitly enabled
and provisioned with the required model/data/dependencies.

## 🔐 Security Notes

Always store secrets in .env, never in code.

Use HTTPS in production.

Rotate Meta & Azure keys regularly.

## 📌 Future Improvements

More granular staff roles and an agronomist approval workflow.

Offline-first support for rural deployments.

Integration with satellite NDVI imagery.

Advanced analytics dashboards.