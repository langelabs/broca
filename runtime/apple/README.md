# Run Broca in the background on macOS

The LaunchAgent starts Broca at login and restarts it if the process exits.
It runs as your macOS user and keeps running after you close Terminal.

## Install and start

Run the following from the root of your Broca checkout on the Mac that will
serve requests. If you already started Broca in a Terminal, stop it first to
free port `9001`.

```bash
agent="$HOME/Library/LaunchAgents/com.langelabs.broca.plist"
logs="$HOME/Library/Logs"

uv sync --locked &&
  mkdir -p "$HOME/Library/LaunchAgents" "$logs" &&
  cp runtime/apple/launchagent.plist "$agent" &&
  plutil -insert ProgramArguments.0 -string "$(pwd -P)/.venv/bin/python" "$agent" &&
  plutil -replace StandardOutPath -string "$logs/broca.out.log" "$agent" &&
  plutil -replace StandardErrorPath -string "$logs/broca.err.log" "$agent" &&
  plutil -lint "$agent" &&
  launchctl bootstrap "gui/$(id -u)" "$agent"
```

Once the API is up, open `http://localhost:9001/` to load the models you want to
serve. Load them again after a restart. You can check the API and read the logs
with the following commands.

```bash
curl -fsS http://127.0.0.1:9001/v1/models
tail -f "$HOME/Library/Logs/broca.out.log" "$HOME/Library/Logs/broca.err.log"
```

## Restart or stop

Restart the service after updating Broca.

```bash
launchctl kickstart -k "gui/$(id -u)/com.langelabs.broca"
```

To stop it for the current login session, unload the agent.

```bash
launchctl bootout "gui/$(id -u)/com.langelabs.broca"
```

Run the `launchctl bootstrap` command from the installation block to start it
again. To disable startup at future logins, delete
`~/Library/LaunchAgents/com.langelabs.broca.plist` after unloading it.
