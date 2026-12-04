# Aerial Sentinel — manual deployment guide

This ZIP is a **Streamlit Community Cloud deployment bundle**. It includes `app.py`, the modular app code, CPU-only PyTorch dependencies, the selected ResNet50 classifier, the YOLO detector, and the dashboard configuration. Raw datasets and training runs are excluded.

The bundle also includes `snowflake.yml.example` for an optional Streamlit-in-Snowflake deployment. Snowflake is a separate host: this app has not been modified to store event history in Snowflake. Its alert history currently uses local SQLite, which may not survive cloud restarts.

## Before you publish

The GitHub repository and Streamlit app will be public. The repository includes the trained model checkpoints. Do not put passwords, MQTT secrets, API keys, private images, or personal data in the repository. The largest model file is about 90 MiB. GitHub blocks files over 100 MiB, warns above 50 MiB, and its browser uploader caps files at 25 MiB, so use Git or GitHub Desktop rather than the browser uploader ([GitHub large-file limits](https://docs.github.com/en/repositories/working-with-files/managing-files/about-large-files-on-github)).

## 1. Publish the bundle to GitHub

Repository: <https://github.com/VisheshRajak/bird-drone-classifier-iot-dashboard>

### Extract the ZIP

1. Download `bird-drone-classifier-streamlit-deploy.zip` to Downloads.
2. Open **PowerShell** and run:

```powershell
$zipPath = "$env:USERPROFILE\Downloads\bird-drone-classifier-streamlit-deploy.zip"
$downloadFolder = "$env:USERPROFILE\Downloads"
Expand-Archive -LiteralPath $zipPath -DestinationPath $downloadFolder -Force
Set-Location "$downloadFolder\bird-drone-classifier-streamlit-deploy"
```

3. Confirm the folder contains `app.py`, `requirements.txt`, `src`, `configs`, and `artifacts`:

```powershell
Get-ChildItem -Force
```

### Push using Git

The provided GitHub repository was empty when checked. If it now contains a README or another commit, use the clone-and-copy fallback below.

1. Install Git for Windows if `git --version` is not recognized.
2. Sign in as **VisheshRajak**, or use an account with write access to this repo. Never paste a password or token into a source file or chat.
3. From the extracted project folder, run:

```powershell
git init -b main
git add .
git status --short
git commit -m "Add Aerial Sentinel deployment"
git remote add origin https://github.com/VisheshRajak/bird-drone-classifier-iot-dashboard.git
git push -u origin main
```

4. If Git asks to authenticate, complete browser sign-in as an account that can write to the repository. If Git says `remote origin already exists`, run `git remote set-url origin https://github.com/VisheshRajak/bird-drone-classifier-iot-dashboard.git` and repeat the push. If Git says `non-fast-forward`, use the fallback below rather than force-pushing.
5. Refresh the repository page. Its root should show `app.py`, `requirements.txt`, `.streamlit`, `src`, `configs`, and `artifacts`.

### Fallback if the GitHub repo already has files

1. In PowerShell, clone the repository into a separate folder:

```powershell
Set-Location "$env:USERPROFILE\Downloads"
git clone https://github.com/VisheshRajak/bird-drone-classifier-iot-dashboard.git bird-drone-classifier-iot-dashboard
```

2. Copy the extracted bundle's files into the clone, replacing same-named starter files. Do **not** copy a `.git` folder. In File Explorer, show hidden items so `.gitignore` is included.
3. Open PowerShell in the clone and run:

```powershell
git add .
git commit -m "Add Aerial Sentinel deployment files"
git push
```

## 2. Deploy to Streamlit Community Cloud

1. Open <https://share.streamlit.io> and sign in with GitHub. Connect the GitHub account that can access the repository. Community Cloud deploys from GitHub, and later pushes to the selected branch trigger updates. See [Streamlit's deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
2. Select **Create app** → **Yup, I have an app**.
3. Choose:
   - **Repository:** `VisheshRajak/bird-drone-classifier-iot-dashboard`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** and choose **Python 3.11** to match this bundle's local runtime. Leave Secrets empty for the first launch; the app does not need secrets to start.
5. Optionally choose an app subdomain. Select **Deploy** and wait for dependency installation and startup. PyTorch and the model files make the first build larger than a basic Streamlit app.
6. If the build fails, open **Manage app / Logs** and check the first dependency or import error. Confirm the repository, branch, root `app.py`, and root `requirements.txt` before changing packages.
7. When it opens, verify **Overview** says the classifier is ready. Then:
   - **Analyze image:** upload a JPG/PNG and review its Bird/Drone score; scores below **Minimum score for a clear label** (75% by default) show **Needs review** and the class the model leans toward. YOLO can add detection boxes.
   - **Sensors & IoT:** select **Inject sample sensor message** to demonstrate an alert, or enter a real MQTT host, port, topic, and credentials in the form.
   - **Live camera:** browser snapshots use a camera available to that visitor's browser and require the visitor to allow camera access. A USB camera attached to your PC is not visible to the hosted server. A network camera must be reachable from the cloud host. Browser snapshots are single-frame predictions. Host camera streams are sampled about every two seconds; score smoothing and a 2-of-3 frame alert check reduce brief flicker. Capture-quality flags ask an operator to review lighting, contrast, and resolution.
8. A public repository normally produces a public app. Uploaded images are sent to the hosting server for inference; tell app users not to upload sensitive images. MQTT needs an internet-reachable broker with suitable TLS and network configuration.

### Configure a real MQTT broker securely

For the public deployment, add credentials through **Manage app → Settings → Secrets**, not GitHub. Use this TOML table with values from your broker provider:

```toml
[mqtt]
host = "mqtt.example.net"
port = 8883
topic = "aerial/+/telemetry"
username = "your-device-user"
password = "your-broker-password"
tls = true
```

Then open **Sensors & IoT** and click **Connect using saved MQTT settings**. Confirm the broker allows connections from Streamlit Community Cloud. For local development, `.streamlit/secrets.toml` is Git-ignored. The simulator demonstrates alert behavior without connecting to real hardware.

The repository's root `packages.txt` includes `libgl1` and `libglib2.0-0`, which OpenCV needs for YOLO imports on the Linux host. Updating this file triggers Community Cloud to install these system dependencies during redeployment.

## 3. Optional: deploy as Streamlit in Snowflake

The Snowflake link opens your account. Use **Snowsight → Projects → Streamlit** or Snowflake CLI for this separate hosting route. Snowflake hosting does not make this a Snowflake telemetry database integration: the app still writes alert history to local SQLite. Snowflake app visibility is controlled by Snowflake roles, rather than by an anonymous public `streamlit.app` URL.

This app uses PyTorch, torchvision, OpenCV, Ultralytics, and other third-party packages. Use a **container runtime**, not a warehouse runtime. Container-runtime apps use Python 3.11 and require a compute pool plus a query warehouse. Installing packages from package indexes requires a Snowflake Artifact Repository or an administrator-configured external access integration (EAI). This bundle pins CPU PyTorch from PyTorch's package index; ask the Snowflake administrator to allow PyPI and `download.pytorch.org` for package installation. If you also connect MQTT from Snowflake, the broker host/port must be permitted by network policy. Snowflake compute charges and account policies apply.

### Snowflake CLI path

1. Sign into [your Snowflake account](https://vzurqvh-bv62922.snowflakecomputing.com). Do not share your password or MFA codes.
2. Ask the account administrator for:
   - A database and schema where your role can create Streamlit objects.
   - A container compute pool and query warehouse, with `USAGE` privileges.
   - A package-access EAI or approved Artifact Repository. This bundle's CPU PyTorch wheel comes from `download.pytorch.org`; confirm that host is permitted too.
   - `CREATE STREAMLIT` and the required database/schema privileges.
3. Install Snowflake CLI using the [official installation guide](https://docs.snowflake.com/en/developer-guide/snowflake-cli/installation/installation). Configure and test a named connection using your account's login method, often browser/SSO. Avoid putting passwords in commands because command history can retain them. Review Snowflake's [Streamlit dependency guidance](https://docs.snowflake.com/en/developer-guide/streamlit/app-development/dependency-management) and [CLI deploy command](https://docs.snowflake.com/en/developer-guide/snowflake-cli/command-reference/streamlit-commands/deploy).
4. In the extracted bundle, copy `snowflake.yml.example` to `snowflake.yml`. Replace `query_warehouse`, `compute_pool`, and `external_access_integrations` with the values supplied by your administrator. Keep `runtime_name` as `SYSTEM$ST_CONTAINER_RUNTIME_PY3_11` and `main_file` as `app.py`.
5. From PowerShell in the extracted bundle folder, run:

```powershell
snow connection test -c YOUR_CONNECTION_NAME
snow streamlit deploy aerial_sentinel -c YOUR_CONNECTION_NAME --open
```

6. If deployment succeeds but no live version appears, open the app in Snowsight or use Snowflake CLI's live-version flow. Check Snowflake app logs for package-index, privilege, compute-pool, or dependency-resolution errors.

If the account cannot allow `download.pytorch.org` or the CPU PyTorch/YOLO packages, this exact app will not start in that Snowflake runtime unchanged. Use Community Cloud or ask the Snowflake administrator to prepare a Snowflake-compatible dependency/build plan.

## Persistence and device notes

- Images and IoT alerts appear in the dashboard.
- Alerts go into a local SQLite file under `runtime/`. On managed cloud hosts, local files may be ephemeral; this bundle does **not** write events to Snowflake.
- Durable, shared alert history needs a code change adding a Snowflake-backed event-store adapter and secure role/secrets configuration. Never put Snowflake credentials in GitHub.

